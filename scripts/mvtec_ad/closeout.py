"""Package an audited MVTec run: deterministic error gallery and historical costs.

CPU only, no model imports or parameter selection. Input results remain frozen.
Shared/amortized pipeline timings never qualify as isolated end-to-end latency.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

OUT_REL = Path('research/outputs/course_p1p2_mvtec_ad_v1')
RUN_REL = Path('runs/course_p1p2_mvtec_ad_v1')
GALLERY_CONFIGS = ('template_common448', 'template_noalign_common448',
                   'ae_common448', 'ad_common448_k4_s17',
                   'ad_native_ad448_k4_s17', 'ac_common448', 'ac_native_ac518')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    require(bool(rows), 'Empty table')
    with Path(path).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def select_cases(errors, classes, count=30):
    """Post-hoc explanation: method/error strata, then class coverage, then fill."""
    rows = sorted((r for r in errors if r['configuration'] in GALLERY_CONFIGS),
                  key=lambda r: (hashlib.sha256(r['image'].encode()).hexdigest(), r['configuration']))
    selected, seen = [], set()

    def pick(candidates):
        for row in candidates:
            if row['image'] not in seen:
                selected.append(dict(row))
                seen.add(row['image'])
                return True
        return False

    for cid in GALLERY_CONFIGS:
        for kind in ('FP', 'FN'):
            pick(r for r in rows if r['configuration'] == cid and r['result'] == kind)
    for cls in classes:
        if cls not in {r['class_name'] for r in selected}:
            pick(r for r in rows if r['class_name'] == cls)
    require(len(selected) <= count, 'Coverage exceeds declared gallery budget')
    while len(selected) < count:
        if not pick(rows):
            break
    require(len(selected) == count and len(seen) == count, 'Insufficient distinct errors')
    return selected


def gpu_availability():
    command = ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
               '--format=csv,noheader,nounits']
    p = subprocess.run(command, capture_output=True, text=True)
    processes = list(csv.reader(p.stdout.splitlines())) if p.returncode == 0 else []
    return dict(utc=datetime.now(timezone.utc).isoformat(), command=command,
                returncode=p.returncode, compute_processes=processes,
                status=('BLOCKED_OTHER_COMPUTE_PROCESS' if processes else
                        'AVAILABLE_NOT_MEASURED') if p.returncode == 0 else 'AVAILABILITY_UNKNOWN',
                isolated_benchmark_status='NOT_RUN', new_model_forwards=0,
                note='Read-only availability observation; no process stopped. Existing timings remain shared/amortized.')


def main(root, audit, dest):
    root, audit, dest = root.resolve(), audit.resolve(), dest.resolve()
    for protected in (root, audit):
        require(dest != protected and dest not in protected.parents, 'Output would contain inputs')
    require(not dest.is_relative_to(root / RUN_REL) and not dest.is_relative_to(root / 'data'),
            'Output must not alter frozen predictions or data')
    review = read(audit / 'review.json')
    require(review['status'] == 'PASS' and review['prediction_records'] == 58725,
            'Successful full numerical audit required')
    for rel, expected in review['input_sha256'].items():
        require(sha(root / rel) == expected, 'Audit input changed: ' + rel)
    for name, expected in review['output_sha256'].items():
        require(sha(audit / name) == expected, 'Audit output changed: ' + name)
    evaluation = read(root / OUT_REL / 'evaluation_receipt.json')
    for name, expected in evaluation['output_sha256'].items():
        require(sha(root / OUT_REL / name) == expected, 'Frozen result changed: ' + name)
    require(sha(root / 'research/course/operating.py') ==
            evaluation['source_sha256']['research/course/operating.py'], 'Operating mask source changed')
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = read(root / 'research/course/mvtec_ad_v1/manifest.json')
    samples = {s['image']: s for s in manifest['samples']}
    freeze = read(root / RUN_REL / 'score_freeze.json')
    metrics = read(root / OUT_REL / 'metrics_by_class.json')
    counts, costs = defaultdict(int), defaultdict(list)
    source_hash = hashlib.sha256()
    for rel, expected in sorted(freeze['metadata_sha256'].items()):
        path = root / RUN_REL / rel
        require(sha(path) == expected, 'Prediction metadata changed: ' + rel)
        meta = read(path)
        if meta['role'] != 'test':
            continue
        cid, cls = meta['configuration'], meta['class_name']
        counts[cid, cls] += 1
        source_hash.update((rel + ':' + expected + '\n').encode())
        for field, value in meta['timing'].items():
            require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                    'Invalid historical cost: ' + field)
            costs[cid, cls, field].append(value)
    require(len(counts) == 435 and sum(counts.values()) == 50025, 'Test cost matrix incomplete')
    cost_rows = []
    for (cid, cls, field), values in sorted(costs.items()):
        unit = 'seconds' if field.endswith('_seconds') else 'bytes' if field.endswith('_bytes') else 'items'
        cost_rows.append(dict(configuration=cid, class_name=cls, component=field, unit=unit,
                              samples=len(values), mean=float(np.mean(values)),
                              median=float(np.median(values)), p95=float(np.quantile(values, .95)),
                              maximum=float(max(values)), isolated=False, end_to_end=False))
    write_csv(dest / 'historical_cost_components.csv', cost_rows)
    save(dest / 'efficiency_availability.json', gpu_availability())
    save(dest / 'historical_cost_receipt.json', dict(status='HISTORICAL_COMPONENTS_VERIFIED',
         test_predictions=50025, class_configurations=435, metadata_identity_sha256=source_hash.hexdigest(),
         shared_allowed=True, isolated=False, new_model_forwards=0,
         limitations=['Components are from the frozen original pipeline, not a fresh benchmark.',
                      'DINO feature extraction and reference scoring were amortized across K/seeds; peaks include the resident reference union.',
                      'Do not add these components to claim standalone end-to-end latency or sum repeated encoder times across configurations.',
                      'Isolated efficiency remains a separate unmet gate.']))
    with (audit / 'fp_fn_index.csv').open() as f:
        errors = list(csv.DictReader(f))
    cases = select_cases(errors, sorted(manifest['classes']))
    spec = importlib.util.spec_from_file_location('frozen_operating', root / 'research/course/operating.py')
    operating = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operating)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = dest / 'gallery'
    folder.mkdir()
    images = []
    for i, row in enumerate(cases, 1):
        sample = samples[row['image']]
        cid, cls = row['configuration'], row['class_name']
        key = hashlib.sha256(row['image'].encode()).hexdigest()[:20]
        base = root / RUN_REL / 'predictions' / cid / cls / key
        meta = read(base.with_suffix('.json'))
        require(sha(base.with_suffix('.npz')) == meta['map_sha256'], 'Gallery map changed')
        require(sha(root / 'data/mvtec_ad/raw' / row['image']) == sample['image_audit']['sha256'], 'RGB changed')
        with Image.open(root / 'data/mvtec_ad/raw' / row['image']) as image:
            rgb = np.asarray(image.convert('RGB').resize((448, 448), Image.Resampling.BILINEAR))
        gt = np.zeros((448, 448), dtype=bool)
        if sample['mask']:
            mask = root / 'data/mvtec_ad/raw' / sample['mask']
            require(sha(mask) == sample['mask_audit']['sha256'], 'GT changed')
            with Image.open(mask) as image:
                gt = np.asarray(image.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
            amap = z['map']
        v = metrics[cid][cls]
        require(float(row['score']) == meta['score'] and float(row['threshold']) == v['threshold']
                and float(row['map_threshold']) == v['map_threshold'], 'Gallery decision identity changed')
        prediction = meta['score'] > v['threshold']
        require((row['result'] == 'FP' and sample['label'] == 0 and prediction) or
                (row['result'] == 'FN' and sample['label'] == 1 and not prediction), 'Not a recorded error')
        pred = operating.operating_mask(amap, v['map_threshold'], cid)
        hit = int((pred & gt).sum())
        row.update(case_id=f'M{i:02}', review_status='PENDING_MODEL_VISUAL_REVIEW',
                   gt_pixels=int(gt.sum()), predicted_pixels=int(pred.sum()), overlap_pixels=hit,
                   gt_pixel_recall=float(hit / gt.sum()) if gt.any() else None,
                   map_min=float(amap.min()), map_max=float(amap.max()),
                   image_sha256=sample['image_audit']['sha256'], prediction_sha256=meta['map_sha256'])
        images.append((rgb, gt, amap, pred))
    pages = []
    for start_index in range(0, 30, 5):
        fig, axes = plt.subplots(5, 4, figsize=(14, 15))
        for j, (row, panels) in enumerate(zip(cases[start_index:start_index+5], images[start_index:start_index+5])):
            rgb, gt, amap, pred = panels
            axes[j, 0].imshow(rgb)
            if gt.any():
                axes[j, 0].contour(gt, levels=[.5], colors=['lime'], linewidths=.65)
            axes[j, 0].set_title(f"{row['case_id']} {row['class_name']} / {row['result']}\n{row['configuration']}", fontsize=9)
            axes[j, 1].imshow(gt, cmap='gray', vmin=0, vmax=1)
            axes[j, 1].set_title('GT mask', fontsize=9)
            axes[j, 2].imshow(amap, cmap='inferno')
            axes[j, 2].set_title(f"Heatmap (per-image scale)\nscore {float(row['score']):.4g} / threshold {float(row['threshold']):.4g}", fontsize=9)
            axes[j, 3].imshow(pred, cmap='gray', vmin=0, vmax=1)
            axes[j, 3].set_title(f"Frozen pixel decision: {row['predicted_pixels']} pixels", fontsize=9)
            for ax in axes[j]:
                ax.axis('off')
        fig.tight_layout()
        path = folder / f'cases_{start_index//5+1}.png'
        fig.savefig(path, dpi=140)
        plt.close(fig)
        pages.append(dict(path=path.relative_to(dest).as_posix(), sha256=sha(path)))
    save(folder / 'receipt.json', dict(status='RENDERED_PENDING_MODEL_VISUAL_REVIEW', cases=cases,
         pages=pages, unique_images=len({r['image'] for r in cases}),
         classes=sorted({r['class_name'] for r in cases}), configurations=sorted({r['configuration'] for r in cases}),
         selection='Post-hoc hash-first distinct errors; configuration/FP-FN coverage, then class coverage, then fill to 30. Explanatory only; not representative prevalence or method selection.',
         heatmap_display='Per-image autoscale, not comparable in intensity across rows; decisions use frozen numerical thresholds.',
         raw_rgb_images_decoded=30, model_forwards=0, human_review=False))
    output_sha = {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*') if p.is_file()}
    save(dest / 'package_receipt.json', dict(status='NUMERICAL_PACKAGE_READY_VISUAL_REVIEW_PENDING',
         utc=datetime.now(timezone.utc).isoformat(), audit_sha256=sha(audit / 'review.json'),
         script_sha256=sha(__file__), operating_sha256=sha(root / 'research/course/operating.py'),
         model_forwards=0, elapsed_seconds=time.monotonic()-start, output_sha256=output_sha))
    print(json.dumps(dict(status='PACKAGE_READY', cases=30, test_cost_records=50025)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.audit, args.out)
