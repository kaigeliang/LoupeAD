"""Reaggregate existing cells only. Provisional: no inference or new metrics."""
import csv
import json
import math
import statistics
from pathlib import Path

base = Path(__file__).resolve().parent
rt = base / 'course_runtime'
manifest = json.loads((base / 'course_manifest.json').read_text())
groups = {'visa12': set(manifest['classes']), 'course6':
          {'candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum'}}
configs = {
    'AnomalyDINO course-adapted': ('anomalydino_native_image_results.json', 'anomalydino_native_pixel_results.json'),
    'HiFusion no-extra-fit': ('hifusion_matched_image_results.json', 'hifusion_matched_pixel_results.json'),
    'WinCLIP Anomalib adapted': ('winclip_course_results.json', 'winclip_course_results.json'),
    'D&C Anomalib adapted (historical candidate)': ('dac_course_results.json', 'dac_course_results.json'),
}
expected_sha = 'b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
rows = []
for name, (image_path, pixel_path) in configs.items():
    image = json.loads((rt / image_path).read_text())
    pixel = json.loads((rt / pixel_path).read_text())
    assert image['manifest_sha256'] == pixel['manifest_sha256'] == expected_sha
    ic = {(c['class'], c['seed'], c['k']): c for c in image['cells']}
    pc = {(c['class'], c['seed'], c['k']): c for c in pixel['cells']}
    assert len(ic) == len(pc) == 144 and ic.keys() == pc.keys()
    for group, names in groups.items():
        for k in manifest['shots']:
            values = {f: [] for f in ('image_auroc', 'pixel_auroc', 'pixel_ap', 'aupro_030', 'recall', 'fpr')}
            for seed in manifest['seeds']:
                for f in values:
                    vs = []
                    for cls in sorted(names):
                        x, y = ic[cls, seed, k], pc[cls, seed, k]
                        if f == 'recall': val = x['tp'] / x['positives']
                        elif f == 'fpr': val = x['fp'] / x['negatives']
                        elif f == 'image_auroc': val = x[f]
                        else: val = y.get('metrics', y.get('pixels'))[f]
                        assert math.isfinite(val)
                        vs.append(val)
                    values[f].append(statistics.mean(vs))
            for f, per_seed in values.items():
                rows.append({'method': name, 'group': group, 'k': k, 'metric': f,
                             'mean': statistics.mean(per_seed), 'std_sample': statistics.stdev(per_seed),
                             'seed0': per_seed[0], 'seed1': per_seed[1], 'seed2': per_seed[2],
                             'status': 'provisional_existing_outputs_geometry_and_parity_not_fully_matched'})
out = base / 'reused_metric_summary_20261117.csv'
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote {len(rows)} metric rows to {out}; no model inference.')
