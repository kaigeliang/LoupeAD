#!/usr/bin/env python3
"""CPU-only plots of already sealed crop6 results; never reads raw scores or GT.

Positive/negative annotations are raw candidate-minus-baseline percentage-point
deltas. FPR reverses the colormap so green consistently means favorable change.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
IMAGE_ARMS = ('AD_P', 'W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion')
PIXEL_ARMS = ('W', 'H', 'L', 'HF', 'LF')
PANELS = (
    ('image', 'auroc', 'Image AUROC', 'HiFusion', 'AD_P', True),
    ('image', 'recall', 'Defect recall', 'HiFusion', 'AD_P', True),
    ('image', 'fpr', 'Normal-image FPR', 'HiFusion', 'AD_P', False),
    ('pixel', 'pixel_ap', 'Pixel AP', 'HF', 'W', True),
    ('pixel', 'aupro_005', 'AUPRO at FPR <= 0.05', 'HF', 'W', True),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def build_deltas(image_rows, pixel_rows):
    all_rows = {'image': image_rows, 'pixel': pixel_rows}
    lookups = {}
    for kind, arms in (('image', IMAGE_ARMS), ('pixel', PIXEL_ARMS)):
        rows = all_rows[kind]
        keys = [(r['class_name'], int(r['seed']), r['condition'], r['arm']) for r in rows]
        expected = {(cls, seed, condition, arm) for cls in CLASSES for seed in SEEDS for condition in CONDITIONS for arm in arms}
        require(len(keys) == len(set(keys)) == len(expected) and set(keys) == expected, kind + ' metric matrix incomplete or duplicated')
        lookups[kind] = dict(zip(keys, rows))
    panels, long_rows = {}, []
    for kind, metric, title, candidate, baseline, higher_better in PANELS:
        matrix = np.empty((len(CLASSES), len(SEEDS) * len(CONDITIONS)), dtype=np.float64)
        for y, cls in enumerate(CLASSES):
            for s, seed in enumerate(SEEDS):
                for c, condition in enumerate(CONDITIONS):
                    a = float(lookups[kind][cls, seed, condition, candidate][metric])
                    b = float(lookups[kind][cls, seed, condition, baseline][metric])
                    require(math.isfinite(a) and math.isfinite(b) and 0 <= a <= 1 and 0 <= b <= 1, 'Expected finite metrics in [0,1]')
                    delta = 100 * (a - b)
                    matrix[y, s * len(CONDITIONS) + c] = delta
                    long_rows.append(dict(class_name=cls, seed=seed, condition=condition, metric=metric, candidate=candidate, baseline=baseline, candidate_value=a, baseline_value=b, delta_percentage_points=delta, higher_is_better=higher_better))
        panels[metric] = matrix
    return panels, long_rows


def render(out, panels, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator

    limit = float(max(1, math.ceil(max(float(np.max(np.abs(v))) for v in panels.values()))))
    norm = Normalize(vmin=-limit, vmax=limit)
    fig, axes = plt.subplots(5, 1, figsize=(15.6, 15.8))
    fig.patch.set_facecolor('white')
    fig.suptitle(title, x=.06, y=.992, ha='left', fontsize=19, fontweight='bold')
    fig.text(.06, .969, 'Each cell: candidate - control, in percentage points (pp).  Green = favorable; red = unfavorable.', ha='left', fontsize=11)
    fig.text(.06, .951, 'FPR uses the reversed color scale: a negative FPR delta is favorable.  The numerical range is identical in every panel.', ha='left', fontsize=10, color='#444444')
    labels = [f'{seed}\n{condition}' for seed in SEEDS for condition in ('Clean', 'Dim 0.7', 'Bright 1.3', 'Shift')]
    for ax, (kind, metric, panel_title, candidate, baseline, higher_better) in zip(axes, PANELS):
        values = panels[metric]
        cmap = plt.get_cmap('RdYlGn' if higher_better else 'RdYlGn_r')
        im = ax.imshow(values, cmap=cmap, norm=norm, interpolation='nearest', aspect='auto')
        direction = 'positive delta better' if higher_better else 'negative delta better'
        ax.set_title(f'{panel_title}   |   {candidate} - {baseline}   |   {direction}', loc='left', fontsize=12, pad=9, fontweight='bold')
        ax.set_xticks(range(12), labels, fontsize=8)
        ax.set_yticks(range(6), CLASSES, fontsize=9)
        ax.tick_params(axis='both', length=0)
        ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=.9)
        ax.tick_params(which='minor', bottom=False, left=False)
        for boundary in (3.5, 7.5):
            ax.axvline(boundary, color='#333333', linewidth=1.5)
        for y in range(6):
            for x in range(12):
                delta = values[y, x]
                red, green, blue, _ = cmap(norm(delta))
                luminance = .2126 * red + .7152 * green + .0722 * blue
                label = '0.0' if abs(delta) < .05 else f'{delta:+.1f}'
                ax.text(x, y, label, ha='center', va='center', fontsize=8, color='black' if luminance > .48 else 'white')
        bar = fig.colorbar(im, ax=ax, fraction=.025, pad=.018)
        bar.ax.set_ylabel('Delta (pp)', fontsize=9)
        bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        bar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.10, right=.935, top=.915, bottom=.055, hspace=.62)
    fig.text(.10, .018, 'Old-six development cohort; K = 4. Three reference seeds and four conditions are repeated measurements of the same 960 images.\nColors visualize effect size; they do not indicate statistical significance or that a joint stability gate passed.', fontsize=9, color='#444444')
    out.mkdir(parents=True, exist_ok=False)
    paths = [out / 'crop6_cell_deltas.png', out / 'crop6_cell_deltas.pdf']
    fig.savefig(paths[0], dpi=170, facecolor='white')
    fig.savefig(paths[1], facecolor='white', metadata={'Title': title, 'Creator': 'crop6_v1/plot_results.py'})
    plt.close(fig)
    return {'shared_symmetric_color_limit_pp': limit, 'annotations': 'raw signed candidate-minus-control percentage points, rounded to1decimal; values<0.05pp displayed0.0', 'FPR_colormap': 'reversed, negative raw delta green', 'files': {p.name: sha(p) for p in paths}}


def run(root):
    started = time.monotonic()
    result_dir = root / 'evaluation/results'
    root_receipt_path = root / 'score_receipt.json'
    result_receipt_path = result_dir / 'evaluation_receipt.json'
    require(root_receipt_path.exists() and result_receipt_path.exists(), 'Score seal and completed evaluation receipt required; no early result access')
    root_receipt, receipt = read(root_receipt_path), read(result_receipt_path)
    require(root_receipt['status'] == 'SCORES_SEALED', 'Root scores are not sealed')
    require(receipt['status'] == 'COMPLETE_VERIFIED', 'Numerically verified completed evaluation required for this plot')
    require(receipt['score_receipt_sha256'] == sha(root_receipt_path), 'Evaluation/rootscore receipt mismatch')
    required = ('image_metrics.csv', 'pixel_metrics.csv')
    for name in required:
        require(sha(result_dir / name) == receipt['outputs'][name], 'Metric CSV hash mismatch: ' + name)
    parsed = []
    for name in required:
        with (result_dir / name).open(newline='') as f:
            parsed.append(list(csv.DictReader(f)))
    panels, rows = build_deltas(*parsed)
    out = result_dir / 'plots'
    output = render(out, panels, 'Crop + whole-image fusion: effects across all 72 class / seed / condition cells')
    csv_path = out / 'cell_deltas.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    output['files'][csv_path.name] = sha(csv_path)
    write(out / 'plot_receipt.json', {'status': 'PLOTS_CREATED_FROM_SEALED_VERIFIED_METRICS', 'created_unix': time.time(), 'script_sha256': sha(__file__), 'root_score_receipt_sha256': sha(root_receipt_path), 'evaluation_receipt_sha256': sha(result_receipt_path), 'input_metric_sha256': {n: sha(result_dir / n) for n in required}, 'metrics': 5, 'cells_per_metric': 72, 'deltas': 360, 'no_raw_score_or_GT_reads': True, 'CPU_only': True, 'elapsed_seconds': time.monotonic() - started, **output})
    print(json.dumps({'status': 'PLOTS_CREATED', 'directory': str(out), 'seconds': time.monotonic() - started}))


def self_test(out):
    image_rows, pixel_rows = [], []
    for cls in CLASSES:
        for seed in SEEDS:
            for condition in CONDITIONS:
                identity = dict(class_name=cls, seed=seed, condition=condition)
                for arm in IMAGE_ARMS:
                    row = dict(**identity, arm=arm, auroc=.8, recall=.7, fpr=.1)
                    if arm == 'HiFusion':
                        row.update(auroc=.83, recall=.72, fpr=.08)
                    image_rows.append(row)
                for arm in PIXEL_ARMS:
                    row = dict(**identity, arm=arm, pixel_ap=.5, aupro_005=.6)
                    if arm == 'HF':
                        row.update(pixel_ap=.54, aupro_005=.65)
                    pixel_rows.append(row)
    panels, rows = build_deltas(image_rows, pixel_rows)
    require(len(rows) == 360 and all(v.shape == (6, 12) for v in panels.values()), 'Wrong panel shape')
    for metric, expected in [('auroc', 3), ('recall', 2), ('fpr', -2), ('pixel_ap', 4), ('aupro_005', 5)]:
        require(np.allclose(panels[metric], expected), 'Percentage-point sign/unit error: ' + metric)
    try:
        build_deltas(image_rows + [image_rows[0]], pixel_rows)
    except ValueError:
        duplicate_rejected = True
    else:
        raise AssertionError('Duplicate metric row accepted')
    try:
        build_deltas(image_rows[:-1], pixel_rows)
    except ValueError:
        incomplete_rejected = True
    else:
        raise AssertionError('Incomplete matrix accepted')
    output = render(out, panels, 'SYNTHETIC UNIT TEST — not an experiment result')
    write(out / 'synthetic_test_receipt.json', {'status': 'PASS', 'synthetic_only': True, 'real_results_read': False, 'raw_scores_or_GT_read': False, 'checks': ['complete72cells_permetric', 'percentage_point_units', 'FPR_negative_delta', 'duplicates_rejected', 'missing_cells_rejected', 'PNG_PDF_rendered'], 'script_sha256': sha(__file__), **output})
    print(json.dumps({'status': 'PASS_SYNTHETIC_ONLY', 'output': str(out)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--self-test-output', type=Path)
    args = parser.parse_args()
    if args.self_test_output:
        self_test(args.self_test_output)
    else:
        run(args.root)
