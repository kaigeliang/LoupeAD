"""Reconstruct normal calibration without importing the producer or region core.

This is a second formula implementation by the same task, not independent
personnel review. It validates sealed descriptors, not remote raw-map bytes.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def need(ok, message):
    if not ok: raise ValueError(message)


def quantile(column, q):
    ordered = sorted(column)
    t = (len(column)-1)*q; lo = math.floor(t); hi = math.ceil(t)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(t-lo)


def audit(directory, protocol_path, manifest_path, expected_receipt, output):
    need(not output.exists(), 'never overwrite audit')
    receipt = json.loads((directory/'receipt.json').read_text())
    need(sha(directory/'receipt.json') == expected_receipt, 'receipt pin')
    protocol = json.loads(protocol_path.read_text())
    need(sha(protocol_path) == receipt['protocol_sha256'], 'protocol binding')
    need(sha(manifest_path) == protocol['inputs']['pins']['assets/manifest.json'], 'manifest binding')
    manifest = json.loads(manifest_path.read_text())
    need(receipt['status'] == 'PASS_CPU_PREFLIGHT_NOT_EVALUATED', 'incomplete preflight')
    need(receipt['normal_maps_checked'] == 1800 and receipt['groups'] == 18 and
         receipt['test_predictions'] == receipt['test_maps_interpreted'] == receipt['encoder_forwards'] == 0
         and not receipt['GT_read'] and not receipt['gpu_work'] and not receipt['gpu_libraries_imported'], 'scope mismatch')
    for name, expected in receipt['artifacts'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts, 'unsafe artifact')
        path = (directory/relative).resolve()
        need(path.is_relative_to(directory.resolve()) and sha(path) == expected, 'artifact hash: '+name)
    with gzip.open(directory/'normal_readouts.json.gz', 'rt') as f: rows = json.load(f)
    groups = json.loads((directory/'normal_calibration.json').read_text())
    widths, arms = protocol['method']['widths'], protocol['arms']
    need(len(rows) == 1800 and len(groups) == 18, 'matrix counts')
    keys = [(row['group'], row['role'], row['image']) for row in rows]
    expected_keys = {(f'{c}_s{s}', role, image) for c in protocol['scope']['classes']
                     for s in protocol['scope']['seeds'] for role in ('normal_fit','normal_threshold')
                     for image in manifest['classes'][c][role]}
    need(len(keys) == len(set(keys)) and set(keys) == expected_keys, 'missing/duplicate/extra normal row')
    differences, decisions = [], 0
    for row in rows:
        for name in ('region','multitop','shuffled'):
            need(len(row[name]) == len(widths) and all(math.isfinite(v) for v in row[name]), 'finite width vectors')
        need(row['region'][0] == row['shuffled'][0] == row['multitop'][0], 'singleton/permutation invariant')
        for j, width in enumerate(widths):
            scale = max(1., abs(row['region'][0])); tol = 2e-10*scale
            need(row['region'][j] <= row['multitop'][j]+tol
                 and row['shuffled'][j] <= row['multitop'][j]+tol, 'spatial mean cannot exceed global top-k')
            for field in ('boxes','shuffled_boxes'):
                y0,x0,y1,x1 = row[field][j]
                need(0 <= y0 < y1 <= 448 and 0 <= x0 < x1 <= 448
                     and y1-y0 == x1-x0 == width, 'valid witness rectangle')
    for group, saved in groups.items():
        fit_rows = [row for row in rows if row['group']==group and row['role']=='normal_fit']
        cal_rows = sorted((row for row in rows if row['group']==group and row['role']=='normal_threshold'), key=lambda r:r['image'])
        computed = {}
        for field in ('region','shuffled','multitop','top2007'):
            columns = [[row[field] for row in fit_rows]] if field=='top2007' else list(zip(*(row[field] for row in fit_rows)))
            medians = [quantile(c,.5) for c in columns]
            iqrs = [quantile(c,.75)-quantile(c,.25) for c in columns]
            need(all(iqr > 1e-6*max(1.,max(abs(v) for v in col)) for iqr,col in zip(iqrs,columns)), 'degenerate fit')
            computed[field] = medians,iqrs
            for key, actual in (('median',medians),('iqr',iqrs)):
                values = [saved['fit'][field][key]] if field=='top2007' else saved['fit'][field][key]
                differences += [abs(a-b) for a,b in zip(actual,values)]
        rebuilt = []
        for row, old in zip(cal_rows,saved['calibration_scores']):
            normalized = {}
            for field,(med,iqr) in computed.items():
                values = [row[field]] if field=='top2007' else row[field]
                normalized[field] = [(v-m)/s for v,m,s in zip(values,med,iqr)]
            region = normalized['region']
            scores = {'HF':row['hf_score'],'MAX':region[0], 'TOP2007':normalized['top2007'][0],
                      'MULTITOP':max(normalized['multitop']), 'REGION':max(region),
                      'SHUFFLED_REGION':max(normalized['shuffled'])}
            scores.update({f'BOX{w}':region[j] for j,w in enumerate(widths) if w!=1})
            need(set(scores)==set(arms)==set(old), 'arm coverage')
            differences += [abs(scores[a]-old[a]) for a in arms]
            rebuilt.append(scores)
        need(len(rebuilt)==len(saved['calibration_scores'])==50, 'calibration row count')
        for arm in arms:
            values = [r[arm] for r in rebuilt]; threshold = sorted(values)[48]
            differences.append(abs(threshold-saved['thresholds'][arm]))
            for value, old in zip(values,saved['calibration_scores']):
                decision = value > threshold
                need(decision == (old[arm]>saved['thresholds'][arm]), 'decision mismatch')
                need(decision == ((1+sum(v>=value for v in values))/51<=.05), 'rank/tie mismatch')
                decisions += 1
    need(max(differences)<=2e-11, 'calibration numerical difference')
    result = dict(status='PASS_SECOND_FORMULA_AUDIT', source_sha256=sha(Path(__file__)),
                  protocol_sha256=sha(protocol_path), preflight_receipt_sha256=expected_receipt,
                  artifact_hashes_verified=len(receipt['artifacts']), normal_records=1800,
                  scalar_comparisons=len(differences), calibration_decisions=decisions,
                  maximum_absolute_difference=max(differences), raw_maps_recomputed=False,
                  GT_read=False, new_predictions=0, personnel_review='PENDING')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--expected-receipt-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    audit(args.directory,args.protocol,args.manifest,args.expected_receipt_sha256,args.output)
