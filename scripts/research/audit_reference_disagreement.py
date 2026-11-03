"""Fixed reference-vote flag versus matched-budget margin, on baseline negatives.

Diagnostic only: not a reinspection detector. Uses existing normal-calibrated
thresholds. python SCRIPT --root REPO --out NEW_JSON
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--root', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()
source = args.root/'research/outputs/crossworktree_direction_audit_v1/extended_failure_details.json'
rows = json.loads(source.read_text())['rows']
configs = ['ad_common448_k4_s'+str(s) for s in [17,29,43]]
groups = defaultdict(list)
all_checks = 0
for row in rows:
    obs = {o['config']:o for o in row['observations']}
    for c in configs:
        assert (obs[c]['score'] > obs[c]['threshold']) == obs[c]['alert']
        assert obs[c]['threshold'] > 0
        all_checks += 1
    if obs[configs[0]]['alert']:
        continue
    groups[row['category']].append(dict(image=row['image'], label=row['label'],
        margin=obs[configs[0]]['score']/obs[configs[0]]['threshold'],
        flag=any(obs[c]['alert'] for c in configs[1:]),
        original_gt_hit=bool(obs[configs[0]]['gt_any_hit'])))
cells = []
def counts(rs):
    return dict(n=len(rs), anomalies=sum(r['label'] for r in rs),
        normals=sum(1-r['label'] for r in rs),
        anomalies_with_original_gt_hit=sum(r['label'] and r['original_gt_hit'] for r in rs))
for category, rs in sorted(groups.items()):
    flagged = [r for r in rs if r['flag']]
    margin = sorted(rs,key=lambda r:(-r['margin'],r['image']))[:len(flagged)]
    cells.append(dict(category=category, baseline_negative=counts(rs),
        disagreement=counts(flagged), margin=counts(margin),
        disagreement_ids=sorted(r['image'] for r in flagged),
        margin_ids=sorted(r['image'] for r in margin)))
totals = {arm:{key:sum(c[arm][key] for c in cells)
                for key in cells[0][arm]} for arm in ['baseline_negative','disagreement','margin']}
out = dict(status='DIAGNOSTIC_NOT_DETECTION', source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    original_rows=len(rows), threshold_checks=all_checks, baseline=configs[0],
    extra_reference_configs=configs[1:], cells=cells, totals=totals,
    limits=['All examples development; base seed fixed to 17, not chosen for performance.',
            'Extra reference sets enlarge support budget; not a K4 single-reference-set method.',
            'Margin uses same per-category flag count in the same known batch.',
            'Flags do not repair errors; no downstream reviewer assumed perfect.',
            'Original GT-hit only diagnostic; no new localization or pixel metrics.'])
with args.out.open('x') as f:
    json.dump(out,f,indent=2)
    f.write('\n')
print(json.dumps(totals,indent=2))
