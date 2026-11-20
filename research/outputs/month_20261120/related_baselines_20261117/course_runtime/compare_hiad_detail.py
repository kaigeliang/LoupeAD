"""Write matched HiAD comparisons using sealed course result files."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'recall', 'fpr')
PIXEL_METRICS = {'pixel_auroc', 'pixel_ap', 'aupro_030'}


def load(name):
    data = json.loads((ROOT / f'{name}.json').read_text())
    assert data['status'].startswith('COMPLETE'), name
    assert data['manifest_sha256'] == 'b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
    index = {(row['class'], row['seed'], row['k']): row for row in data['cells']}
    assert len(data['cells']) == len(index) == 144, name
    return data, index


def value(row, metric):
    if metric == 'recall':
        return row['tp'] / row['positives']
    if metric == 'fpr':
        return row['fp'] / row['negatives']
    if metric in PIXEL_METRICS:
        return row.get('pixels', row.get('metrics'))[metric]
    return row[metric]


def emit(name, rows):
    final = ROOT / f'{name}.csv'
    tmp = final.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    tmp.replace(final)


def compare(second_arm, second_name, original):
    assert original.keys() == second_arm.keys()
    shots = defaultdict(list)
    classes = defaultdict(list)
    cells = []
    for (category, seed, shot), left in sorted(original.items()):
        key = (category, seed, shot)
        right = second_arm[key]
        assert (left['positives'], left['negatives']) == (right['positives'], right['negatives']), key
        for metric in METRICS:
            left_pct, right_pct = (100 * value(data, metric) for data in (left, right))
            row = {'class': category, 'seed': seed, 'k': shot, 'metric': metric,
                   'HiAD_original_pct': left_pct, f'{second_name}_pct': right_pct,
                   'HiAD_original_minus_comparator_pp': left_pct - right_pct}
            cells.append(row)
            shots[shot, metric].append(row)
            classes[category, shot, metric].append(row)
    emit(f'hiad_vs_{second_name}_cells', cells)
    emit(f'hiad_vs_{second_name}_by_class', [
        {'class': category, 'k': shot, 'metric': metric,
         **{column: mean(row[column] for row in rows) for column in list(rows[0])[4:]}}
        for (category, shot, metric), rows in sorted(classes.items())
    ])
    shot_rows = []
    for (shot, metric), rows in sorted(shots.items()):
        by_seed = [[row for row in rows if row['seed'] == seed] for seed in range(3)]
        assert all(len(seed_rows) == 12 for seed_rows in by_seed)
        row = {'k': shot, 'metric': metric}
        for field in list(rows[0])[4:]:
            seed_values = [mean(item[field] for item in seed_rows) for seed_rows in by_seed]
            row[field] = mean(seed_values)
            row[field + '_seed_sd'] = stdev(seed_values)
        shot_rows.append(row)
    emit(f'hiad_vs_{second_name}_shots', shot_rows)


if __name__ == '__main__':
    _, original = load('hiad_tai_course_results')
    _, images = load('hifusion_matched_image_results')
    _, pixels = load('hifusion_matched_pixel_results')
    assert images.keys() == pixels.keys()
    hifusion = {key: {**row, 'pixels': pixels[key]['metrics']} for key, row in images.items()}
    compare(hifusion, 'hifusion_no_extra_fit', original)
    if (ROOT / 'hiad_tai_low_detail_course_results.json').exists():
        _, low = load('hiad_tai_low_detail_course_results')
        compare(low, 'hiad_low_detail', original)
