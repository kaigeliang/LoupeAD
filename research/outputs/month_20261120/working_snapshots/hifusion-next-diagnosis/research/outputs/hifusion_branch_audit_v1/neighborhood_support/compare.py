"""Compare the spatial-support rule with HN-015 at matched image identities."""
from pathlib import Path
import csv
import json
from collections import Counter

here = Path(__file__).resolve().parent
def load(path):
    return json.loads(path.read_text())

arm = 'MaskedReference'
prior = here.parent / 'foreground_response/evaluation'
current = here / 'evaluation'
def indexed(folder):
    return {(r['image'], r['seed']): r for r in load(folder / 'per_image.json')}

a, b = indexed(prior), indexed(current)
assert a.keys() == b.keys() and len(a) == 6486
changed = []
transitions = Counter()
for identity, old in a.items():
    new = b[identity]
    assert old['label'] == new['label']
    for mode in ('cal', 'roc'):
        before, after = old[mode][arm], new[mode][arm]
        if before != after:
            key = (mode, 'TP' if old['label'] else 'FP', 'gain' if after else 'loss')
            transitions[' '.join(key)] += 1
            changed.append([*identity, old['class_name'], *key])
with (here / 'changed.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['image','seed','class','threshold','event','change'])
    writer.writerows(changed)
old, new = [load(folder / 'results.json') for folder in (prior, current)]
x,y = [r['summary'][arm] for r in (old,new)]
matched = all(i['arms'][arm]['roc']['FP'] == j['arms'][arm]['roc']['FP']
              and (i['class_name'],i['seed']) == (j['class_name'],j['seed'])
              for i,j in zip(old['cells'],new['cells'], strict=True))
gate = (matched and all(y['auroc']['seed_values'][s] > v for s,v in x['auroc']['seed_values'].items())
        and y['roc_recall']['mean'] >= x['roc_recall']['mean']
        and y['totals']['cal']['TP'] >= x['totals']['cal']['TP']
        and y['totals']['cal']['FP'] <= x['totals']['cal']['FP'])
report = dict(baseline=x,candidate=y,matched_roc_fp=matched,gate_pass=gate,transitions=transitions)
(here/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report))
