"""Register VisA RGBs and freeze PCB counterpart candidates without scores or masks."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rgb(root, sample):
    payload = (root / sample['image']).read_bytes()
    assert sha(payload) == sample['image_audit']['sha256'], sample['image']
    with Image.open(io.BytesIO(payload)) as im:
        return np.asarray(im.convert('RGB').resize((448, 448), Image.Resampling.BILINEAR))


def warp(image, transform, size=448):
    return cv2.warpAffine(image, np.asarray(transform), (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def patch_score(target, aligned, box):
    x0, y0, x1, y1 = box
    a = target[y0:y1, x0:x1].astype(np.float64).ravel()
    b = aligned[y0:y1, x0:x1].astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    divisor = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / divisor) if divisor else 0.0


def register(image, target, boxes):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small_target = cv2.resize(target, (224, 224), interpolation=cv2.INTER_AREA)
    candidates = []
    for orientation in (0, 180):
        oriented = gray if orientation == 0 else cv2.rotate(gray, cv2.ROTATE_180)
        try:
            ecc, matrix = cv2.findTransformECC(
                small_target, cv2.resize(oriented, (224, 224), interpolation=cv2.INTER_AREA),
                np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 65, 1e-5))
        except cv2.error:
            candidates.append(dict(orientation=orientation, passed=False, reason='ecc_failed'))
            continue
        matrix = matrix.astype(np.float64)
        linear = matrix[:, :2]
        matrix[:, 2] = 2 * matrix[:, 2] + .5 * (1 - linear.sum(axis=1))
        singular = np.linalg.svd(linear, compute_uv=False)
        rotation = np.degrees(np.arctan2(linear[1, 0] - linear[0, 1],
                                         linear[0, 0] + linear[1, 1]))
        alignment = warp(oriented, matrix)
        correlations = [patch_score(target, alignment, box) for box in boxes]
        median = float(np.median(correlations))
        reasons = []
        if ecc < .80:
            reasons.append('ecc')
        if sum(x >= .55 for x in correlations) < 3 or median < .68:
            reasons.append('landmarks')
        if (singular.min() < .82 or singular.max() > 1.22 or np.linalg.det(linear) <= 0
                or abs(rotation) > 15 or np.linalg.norm(matrix[:, 2]) > 60):
            reasons.append('pose')
        combined = matrix.copy()
        if orientation == 180:
            combined = -combined
            combined[:, 2] += 447
        candidates.append(dict(orientation=orientation, passed=not reasons, reasons=reasons,
                               ecc=float(ecc), correlations=correlations, median=median,
                               matrix=combined.tolist(), oriented_matrix=matrix.tolist()))
    accepted = sorted([x for x in candidates if x['passed']], key=lambda x: -x['median'])
    if len(accepted) == 2 and accepted[0]['median'] - accepted[1]['median'] < .10:
        return None, 'ambiguous_orientation', candidates
    return (accepted[0], None, candidates) if accepted else (None, 'no_passing_orientation', candidates)


def panel(root, info, samples, pair_rows, out):
    width, height = 176, 190
    canvas = Image.new('RGB', (width * 6, height * len(pair_rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    slots = [v['box'] for v in info['slots'].values()]
    for i, row in enumerate(pair_rows):
        for j, item in enumerate(row):
            image = rgb(root, samples[item['image']])
            if item['alignment']:
                image = warp(image, item['alignment']['matrix'])
            canvas.paste(Image.fromarray(image).resize((width, width)), (j * width, i * height))
            if item['alignment']:
                for x0, y0, x1, y1 in slots:
                    draw.rectangle((j * width + x0 * width / 448, i * height + y0 * width / 448,
                                    j * width + x1 * width / 448, i * height + y1 * width / 448),
                                   outline='yellow', width=1)
            draw.text((j * width + 4, i * height + width + 1),
                      f"{Path(item['image']).parent.name}/{Path(item['image']).stem}", fill='black')
    canvas.save(out)


def qualify(protocol, project, out):
    raw_protocol = protocol.read_bytes()
    p = json.loads(raw_protocol)
    manifest = (project / 'research/course/visa12_v1/manifest.json').read_bytes()
    assert sha(manifest) == p['manifest_sha256']
    root = project / 'data/visa12/raw'
    cv2.setNumThreads(1)
    result = dict(protocol_sha256=sha(raw_protocol), script_sha256=sha(Path(__file__).read_bytes()),
                  classes={})
    for category, info in p['geometry'].items():
        samples = {r['image']: r for r in json.loads(manifest)['samples']
                   if r['class_name'] == category and r['role'] == 'test'}
        assert len(samples) == 201
        target = cv2.cvtColor(rgb(root, samples[info['anchor']]), cv2.COLOR_RGB2GRAY)
        rows = {}
        for image, sample in sorted(samples.items()):
            aligned, reason, candidates = register(rgb(root, sample), target, info['orientation_landmarks'])
            rows[image] = dict(image=image, label=sample['label'], alignment=aligned,
                               rejection=reason, attempts=candidates, matches=[])
        landmarks = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 1]
                              for b in info['orientation_landmarks']])
        positions = {i: landmarks @ np.array(r['alignment']['oriented_matrix']).T
                     for i, r in rows.items() if r['alignment']}
        for image, row in rows.items():
            if not row['label'] or not row['alignment']:
                continue
            candidates = []
            seen = {samples[image]['image_audit']['decoded_sha256']}
            for normal, other in rows.items():
                if (other['label'] or not other['alignment'] or normal == info['anchor']
                        or row['alignment']['orientation'] != other['alignment']['orientation']):
                    continue
                rms = float(np.sqrt(np.sum((positions[normal] - positions[image])**2, axis=1).mean()))
                if rms <= 28:
                    candidates.append((rms, normal))
            for rms, normal in sorted(candidates):
                decoded = samples[normal]['image_audit']['decoded_sha256']
                if decoded not in seen:
                    row['matches'].append(dict(image=normal, pose_rms=rms))
                    seen.add(decoded)
            row['candidate_count'] = len(row['matches'])
            row['matches'] = row['matches'][:5]
            if len(row['matches']) < 5:
                row['rejection'] = 'fewer_than_five_normal_counterparts'
        sorted_rows = sorted(rows.values(), key=lambda r: sha(('c-pair-visual-v1:' + r['image']).encode()))
        approved = [r for r in sorted_rows if r['label'] and not r['rejection']]
        review = approved[:3]
        rotated = [r for r in approved if r['alignment']['orientation'] == 180 and r not in review]
        if rotated:
            review.append(rotated[0])
        if approved:
            boundary = min(approved, key=lambda r: r['alignment']['median'])
            if boundary not in review:
                review.append(boundary)
        if review:
            panel(root, info, samples, [[r, *[rows[x['image']] for x in r['matches']]] for r in review],
                  out / f'{category}.png')
        result['classes'][category] = dict(anchor=info['anchor'], review=[x['image'] for x in review],
                                           rows=list(rows.values()))
        print(category, sum(r['alignment'] is not None for r in rows.values()), len(approved), flush=True)
    (out / 'pairs.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'project', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    qualify(args.protocol, args.project, args.out)
