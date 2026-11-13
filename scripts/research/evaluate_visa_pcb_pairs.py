"""Evaluate the sealed VisA PCB geometry using archived common448 distance maps."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def checked(path, expected):
    payload = path.read_bytes()
    assert digest(payload) == expected, path
    return payload


def maps(root, protocol_sha, *, expected_forwards=0):
    metadata = json.loads((root / 'replay.json').read_bytes())
    assert metadata['protocol_sha256'] == protocol_sha
    assert metadata['encoder_forwards'] == expected_forwards
    assert metadata['training'] == metadata['gt_read'] == 0
    assert metadata['n_maps'] == 3 * len(metadata['rows'])
    with np.load(io.BytesIO(checked(root / 'arrays.npz', metadata['arrays_sha256'])), allow_pickle=False) as z:
        native, keep = z['native'], z['keep']
    assert native.shape == (len(metadata['rows']), 3, 32, 32)
    assert keep.shape == (len(metadata['rows']), 32, 32) and keep.dtype == np.bool_
    output = {}
    for row, dist, support in zip(metadata['rows'], native, keep, strict=True):
        assert row['image'] not in output
        assert np.isfinite(dist).all() and (dist[:, ~support] == 0).all()
        assert np.array_equal(np.sort(dist.reshape(3, -1).astype(np.float64), axis=1)[:, -10:].mean(axis=1),
                              row['scores'])
        pct = np.zeros_like(dist, dtype=np.float64)
        pct[:, support] = rankdata(dist[:, support], axis=1) / support.sum()
        output[row['image']] = (dist.astype(np.float64), pct)
    return output


def transformed(mask, matrix, inverse):
    import cv2

    flags = cv2.INTER_NEAREST | (cv2.WARP_INVERSE_MAP if inverse else 0)
    return cv2.warpAffine(mask, np.asarray(matrix), (448, 448), flags=flags)


def token_weights(mask):
    return mask.reshape(32, 14, 32, 14).sum(axis=(1, 3), dtype=np.int32)


def region_values(weights, dist, pct):
    held = pct[2]
    return [float(np.average(v, weights=weights)) for v in (
        dist[2], held, held - .25 * pct[0], held - .25 * np.minimum(pct[0], pct[1]),
    )]


def detect_rows(rows, archive):
    results = []
    for row in rows:
        dist, pct = archive[row['image']]
        held = dist[2]
        arms = (held, held * (1 - .25 * pct[0]), held * (1 - .25 * np.minimum(pct[0], pct[1])))
        results.append(dict(image=row['image'], label=row['label'],
                            scores=[float(np.sort(v.ravel())[-10:].mean()) for v in arms]))
    normals = np.array([x['scores'] for x in results if x['label'] == 0])
    anomaly = np.array([x['scores'] for x in results if x['label'] == 1])
    assert len(normals) in (50, 60, 100, 101) and len(anomaly) == 100
    sort = np.sort(normals, axis=0)
    assert np.all(sort[-5] > sort[-6]), 'Equal-budget cutoff tie'
    threshold = (sort[-5] + sort[-6]) / 2
    fp = (normals > threshold).sum(axis=0)
    assert (fp == 5).all()
    tp = anomaly > threshold
    return dict(rows=results, fp=fp.tolist(), tp=tp.sum(axis=0).tolist(),
                threshold=threshold.tolist(), lost=(tp[:, [0]] & ~tp).sum(axis=0).tolist(),
                gained=(~tp[:, [0]] & tp).sum(axis=0).tolist())


def assess_regions(rows, slots, archive, samples, rgb_root):
    import cv2
    from PIL import Image

    regions = []
    for row in rows.values():
        if not row['label'] or row['rejection']:
            continue
        sample = samples[row['image']]
        payload = checked(rgb_root / sample['mask'], sample['mask_audit']['sha256'])
        with Image.open(io.BytesIO(payload)) as im:
            original = (np.asarray(im.convert('L')) > 0).astype(np.uint8)
        assert original.shape == tuple(sample['image_audit']['size_wh'][::-1])
        n, components, _, _ = cv2.connectedComponentsWithStats(original, connectivity=8)
        assert n > 1
        source_transform = row['alignment']['matrix']
        for i in range(1, n):
            canvas = cv2.resize((components == i).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
            anchor = transformed(canvas, source_transform, inverse=True)
            size, anchor_size = int(canvas.sum()), int(anchor.sum())
            slot = [name for name, v in slots.items()
                    if anchor_size > 0 and
                    anchor[v['box'][1]:v['box'][3], v['box'][0]:v['box'][2]].sum() >= .8 * anchor_size]
            record = dict(image=row['image'], component=i, size=size, anchor_size=anchor_size, slots=slot)
            regions.append(record)
            if len(slot) != 1:
                record['rejection'] = 'no_unique_slot'
                continue
            if (anchor_size < .9 * size or np.count_nonzero(token_weights(canvas)) < 2
                    or any(border.any() for border in (anchor[0], anchor[-1], anchor[:, 0], anchor[:, -1]))):
                record['rejection'] = 'anchor_coverage'
                continue
            values, matched = [], []
            for match in row['matches']:
                name = match['image']
                moved = transformed(anchor, rows[name]['alignment']['matrix'], inverse=False)
                weights = token_weights(moved)
                if (moved.sum() < .9 * size or np.count_nonzero(weights) < 2
                        or any(border.any() for border in (moved[0], moved[-1], moved[:, 0], moved[:, -1]))):
                    continue
                matched.append(name)
                values.append(region_values(weights, *archive[name]))
            if len(matched) != 5:
                record.update(rejection='normal_coverage', usable_normal_count=len(matched))
                continue
            observed = np.array(region_values(token_weights(canvas), *archive[row['image']]))
            controls = np.array(values)
            wins = ((observed > controls) + .5 * (observed == controls)).mean(axis=0)
            record.update(slot=slot[0], normal_ids=matched, anomaly=observed.tolist(),
                          normal=controls.tolist(), wins=wins.tolist())
    eligible = [r for r in regions if 'wins' in r]
    by_image = {}
    for record in eligible:
        by_image.setdefault(record['image'], []).append(record['wins'])
    win_rates = np.mean([np.mean(v, axis=0) for v in by_image.values()], axis=0) if by_image else None
    return dict(regions=regions, eligible_images=len(by_image), eligible_regions=len(eligible),
                paired_wins=win_rates.tolist() if win_rates is not None else None)


def evaluate(paths):
    import cv2

    protocol_sha = digest(paths.spatial_protocol.read_bytes())
    freeze = json.loads(paths.freeze.read_bytes())
    qualification = json.loads(checked(paths.pairs, freeze['geometry_sha256']))
    p = json.loads(checked(paths.pair_protocol, qualification['protocol_sha256']))
    manifest = json.loads(checked(paths.project / 'research/course/visa12_v1/manifest.json',
                                  p['manifest_sha256']))
    samples = {r['image']: r for r in manifest['samples']}
    archive = maps(paths.normal_maps, protocol_sha)
    anomalous = maps(paths.anomaly_maps, protocol_sha)
    assert len(archive) == 602 and len(anomalous) == 200 and not archive.keys() & anomalous.keys()
    archive.update(anomalous)
    cv2.setNumThreads(1)
    output = {}
    for category, cls in qualification['classes'].items():
        rows = {r['image']: r for r in cls['rows']}
        assert len(rows) == 201 and sum(r['label'] for r in rows.values()) == 100
        detection = detect_rows(list(rows.values()), archive)
        region = assess_regions(rows, p['geometry'][category]['slots'], archive, samples,
                                paths.project / 'data/visa12/raw')
        output[category] = dict(detection=detection, region=region)
        print(category, detection['tp'], region['eligible_images'], region['paired_wins'], flush=True)
    adequate = all(v['region']['eligible_images'] >= 10 for v in output.values())
    gains = [v['region']['paired_wins'] for v in output.values()]
    qualifies = adequate and all(g[3] - max(g[1], g[2]) >= .05 for g in gains)
    with paths.out.open('x') as handle:
        json.dump(dict(freeze_sha256=digest(paths.freeze.read_bytes()),
                       evaluator_sha256=digest(Path(__file__).read_bytes()), classes=output,
                       enough_regions=adequate, regional_gate_pass=qualifies), handle,
                  indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pair_protocol', 'freeze', 'spatial_protocol', 'pairs', 'normal_maps',
                 'anomaly_maps', 'project', 'out'):
        parser.add_argument(name, type=Path)
    evaluate(parser.parse_args())
