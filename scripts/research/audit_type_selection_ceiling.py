"""Post-hoc selection ceilings, not a deployable router or calibrated evaluation.

Usage: python3 scripts/research/audit_type_selection_ceiling.py --root . --out FILE
Only reads frozen scores/types; writes a new diagnostic receipt.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    base = args.root / 'research/outputs/crossworktree_direction_audit_v1'
    names = ['extended_failure_details.json', 'extended_defect_type_join.json']
    data = [json.loads((base / n).read_text()) for n in names]
    types = {r['image']: r['types'] for r in data[1]['rows']}
    rows = data[0]['rows']
    normals = [r for r in rows if r['label'] == 0]
    selected = [r for r in rows if r['label'] == 1 and len(types[r['image']]) == 1]
    configs = sorted(o['config'] for o in selected[0]['observations'])
    counts = defaultdict(list)
    for r in normals:
        for o in r['observations']:
            counts[r['category'], o['config']].append(o['score'])
    checks = 0
    for r in selected:
        for o in r['observations']:
            scores = counts[r['category'], o['config']]
            n = sum(s >= o['score'] for s in scores)
            assert n == o['normal_at_or_above'] and len(scores) == o['normal_comparators']
            checks += 1
    result = {}
    for metric in ['normal_cost_le_10pct', 'original_alert', 'original_gt_hit']:
        def hit(r, c):
            o = next(o for o in r['observations'] if o['config'] == c)
            if metric == 'normal_cost_le_10pct':
                return 10 * o['normal_at_or_above'] <= o['normal_comparators']
            return bool(o['alert' if metric == 'original_alert' else 'gt_any_hit'])
        arms = {}
        for mode in ['global', 'category', 'type', 'category_type', 'instance']:
            groups = defaultdict(list)
            for r in selected:
                key = {'global': 'all', 'category': r['category'],
                       'type': types[r['image']][0],
                       'category_type': r['category'] + '/' + types[r['image']][0],
                       'instance': r['image']}[mode]
                groups[key].append(r)
            cells = []
            for key, group in sorted(groups.items()):
                coverage = {c: sum(hit(r, c) for r in group) for c in configs}
                best = max(coverage.values())
                cells.append({'group': key, 'n': len(group), 'coverage': coverage,
                              'best': best, 'ties': [c for c in configs if coverage[c] == best]})
            arms[mode] = {'oracle_coverage': sum(x['best'] for x in cells), 'groups': cells}
        result[metric] = arms
    normal_alerts = {c: sum(next(o for o in r['observations'] if o['config'] == c)['alert']
                            for r in normals) for c in configs}
    out = {'status': 'POSTHOC_ORACLE_DIAGNOSTIC_NOT_ROUTER', 'single_type_n': len(selected),
           'mixed_excluded': len(types)-len(selected), 'normal_n': len(normals),
           'normal_rank_checks': checks, 'normal_original_alerts': normal_alerts,
           'input_sha256': {n: hashlib.sha256((base/n).read_bytes()).hexdigest() for n in names},
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'results': result,
           'limits': ['All examples are development; test anomalies select every oracle.',
                      'No normal routing rule: no combined false-positive rate is established.',
                      'Rank coverage is an empirical diagnostic, not calibration.',
                      'Separate image-alert and GT-hit ceilings can select different configurations.',
                      'Six configurations are four architectures, including three AD seeds.',
                      'Type source is filename join, not independent semantic annotation review.']}
    with args.out.open('x') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    print(json.dumps({m: {k: v['oracle_coverage'] for k, v in arms.items()}
                      for m, arms in result.items()}, indent=2))


if __name__ == '__main__':
    main()
