"""Post-hoc paired image bootstrap conditional on frozen calibration and references."""
import argparse, json
from pathlib import Path
import numpy as np
from common import ROOT, save_json, sha256

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
run = p.parse_args().run.resolve()
selection = json.loads((ROOT / 'research/outputs/mvtec_rotation_expanded_v1/selection.json').read_text())
rows = json.loads((run / 'scores.json').read_text())
metrics = json.loads((run / 'analysis/metrics.json').read_text())
threshold = {(m['class'], m['seed'], m['arm']): m['threshold'] for m in metrics}
labels = {x['image']: x['label'] for x in selection['samples']}
data = {(r['class_name'], r['seed'], r['image'], r['arm']): r['score'] for r in rows if r['role'] == 'development_query'}
draws = 10000
results = {}
for arm in ('two_mean', 'score_mean', 'aligned_mean'):
    rng = np.random.default_rng(20261027)  # Same resampled images across arms.
    differences = {0: [], 1: []}
    for cls, spec in selection['classes'].items():
        for y in (0, 1):
            images = [x for x in spec['queries'] if labels[x] == y]
            values = []
            for image in images:
                changes = []
                for seed in (17, 29, 43):
                    a = data[(cls, seed, image, arm)] > threshold[(cls, seed, arm)]
                    b = data[(cls, seed, image, 'single')] > threshold[(cls, seed, 'single')]
                    changes.append(int(a) - int(b))
                values.append(np.mean(changes))
            differences[y].append(np.asarray(values))
    results[arm] = {}
    for y, name in ((0, 'macro_fpr_delta'), (1, 'macro_recall_delta')):
        values = differences[y]
        samples = np.zeros(draws)
        for v in values:
            samples += np.mean(v[rng.integers(len(v), size=(draws, len(v)))], axis=1) / len(values)
        results[arm][name] = {'point': float(np.mean([v.mean() for v in values])), 'percentile_95': [float(x) for x in np.quantile(samples, [.025, .975])]}
out = {'status': 'PASS', 'draws': draws, 'seed': 20261027, 'results': results,
       'scope': 'Post-hoc paired image-stratified bootstrap within class and label; seed results for each image remain together. Fixed calibration thresholds, selected references and historically exposed dataset; intervals do not account for selection or acquisition-group dependence.',
       'script_sha256': sha256(__file__)}
save_json(run / 'analysis/conditional_bootstrap.json', out)
print(json.dumps(out, indent=2))
