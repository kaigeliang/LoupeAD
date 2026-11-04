"""Source-paired cache audit; differing input protocols prevent a causal method ranking.

No model imports, image/GT decoding, threshold fitting, or new training.
Run with --repo <repository> --out <new-directory>.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

CONDITIONS = ['clean', 'dim', 'bright', 'rot_p12', 'rot_m12', 'blur', 'combined']
ALIASES = {'rotate_plus': 'rot_p12', 'rotate_minus': 'rot_m12'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    inputs = {}

    def read(rel, compressed=False):
        raw = (args.repo / rel).read_bytes()
        inputs[rel] = digest(raw)
        return gzip.decompress(raw) if compressed else raw

    def js(rel):
        return json.loads(read(rel))

    sr = 'research/outputs/space_rtc_v1/'
    ar = 'research/outputs/acquisition_state_v1/'
    manifest = js(sr + 'manifest.json')
    ss = js(sr + 'prediction_seal.json')
    sb = read(sr + 'predictions.json.gz', True)
    assert digest(sb) == ss['files']['predictions.json']
    sp = [r for r in json.loads(sb) if r['arm'] == 'space']
    asp = read(ar + 'results/predictions.json')
    ass = js(ar + 'results/prediction_seal.json')
    assert digest(asp) == ass['predictions_sha256']
    thresholds_raw = read(ar + 'results/thresholds.json')
    assert digest(thresholds_raw) == ass['thresholds_sha256']
    thresholds = json.loads(thresholds_raw)
    ap = json.loads(asp)
    protocol = js(ar + 'protocol.json')
    assert digest((args.repo / (ar + 'protocol.json')).read_bytes()) == ass['protocol_sha256']
    assert protocol['parent_sha256']['cohort.json'] == manifest['cohort_sha256']
    assert digest((args.repo / (sr + 'manifest.json')).read_bytes()) == ss['manifest_sha256']
    samples = {r['id']: r for r in manifest['samples']}
    query = {sid for sid, r in samples.items() if r['role'] == 'query'}
    cal = {sid for sid, r in samples.items() if r['role'] == 'cal'}
    assert {r['id'] for r in ap if r['role'] == 'query'} == query
    assert {r['id'] for r in ap if r['role'] == 'cal'} == cal
    assert len(query) == 128 and len(cal) == 40
    raw_root = protocol['data_root'].rstrip('/') + '/'
    for sid in query | cal | {s for ids in manifest['references'].values() for s in ids}:
        assert ass['bindings'][raw_root + sid] == manifest['identities'][sid]['sha256'], sid

    ad = []
    for r in ap:
        if r['role'] != 'query':
            continue
        ad.append(dict(id=r['id'], class_name=r['class_name'], label=samples[r['id']]['label'],
                       condition=ALIASES.get(r['condition'], r['condition']), score=r['scores'][0],
                       threshold=thresholds[r['class_name']]['official'],
                       alert=r['scores'][0] > thresholds[r['class_name']]['official']))
    indices = {name: {(r['id'], r['condition']): r for r in rows}
               for name, rows in [('AnomalyDINO', ad), ('SPACE', sp)]}
    expected = {(sid, cond) for sid in query for cond in CONDITIONS}
    for idx in indices.values():
        assert len(idx) == 896 and idx.keys() == expected
        for (sid, _), r in idx.items():
            assert r['label'] == samples[sid]['label'] and r['class_name'] == samples[sid]['class_name']
            assert r['alert'] == (r['score'] > r['threshold'])

    # Cross-check the independently archived original evaluation, not a new implementation of inference.
    original_csv = list(csv.DictReader(io.StringIO(read(ar + 'results/evaluation/per_image.csv.gz', True).decode())))
    official_csv = [r for r in original_csv if r['arm'] == 'official']
    assert len(official_csv) == 896
    for r in official_csv:
        x = indices['AnomalyDINO'][r['id'], ALIASES.get(r['condition'], r['condition'])]
        assert x['label'] == int(r['label'])
        assert x['alert'] == (r['alarm'] == 'True')
        assert x['score'] == float(r['score']) and x['threshold'] == float(r['threshold'])
    original_space = js(sr + 'evaluation/summary.json')['metrics']['space']

    def measure(name, ids, conds):
        idx = indices[name]
        result = Counter({k: 0 for k in ['normal_n', 'anomaly_n', 'FP', 'FN', 'new_FP', 'new_FN', 'removed_FP', 'rescued_FN']})
        for sid in ids:
            label = samples[sid]['label']
            clean = idx[sid, 'clean']['alert']
            for cond in conds:
                alert = idx[sid, cond]['alert']
                result['anomaly_n' if label else 'normal_n'] += 1
                result['FN' if label else 'FP'] += int(not alert if label else alert)
                if clean != alert:
                    result[('rescued_FN' if alert else 'new_FN') if label else ('new_FP' if alert else 'removed_FP')] += 1
        result = dict(result)
        base_fp = sum(samples[s]['label'] == 0 and idx[s, 'clean']['alert'] for s in ids)
        base_fn = sum(samples[s]['label'] == 1 and not idx[s, 'clean']['alert'] for s in ids)
        assert result['FP'] == base_fp * len(conds) + result['new_FP'] - result['removed_FP']
        assert result['FN'] == base_fn * len(conds) + result['new_FN'] - result['rescued_FN']
        return result

    metrics = {}
    for name in indices:
        metrics[name] = {}
        for cls in ['pooled', 'capsules', 'cashew']:
            ids = sorted(s for s in query if cls == 'pooled' or samples[s]['class_name'] == cls)
            metrics[name][cls] = {c: measure(name, ids, CONDITIONS[1:] if c == 'perturbed' else [c])
                                  for c in CONDITIONS + ['perturbed']}
            if name == 'SPACE':
                for c, m in metrics[name][cls].items():
                    for key in ['normal_n', 'anomaly_n', 'FP', 'FN']:
                        assert m[key] == original_space[cls][c]['total'][key]
    common = sorted(s for s in query if all(idx[s, 'clean']['alert'] == bool(samples[s]['label']) for idx in indices.values()))
    common_metrics = {name: {c: measure(name, common, CONDITIONS[1:] if c == 'perturbed' else [c])
                             for c in CONDITIONS + ['perturbed']} for name in indices}
    worst = {}
    for name, idx in indices.items():
        worst[name] = {}
        for label, key in [(0, 'normal'), (1, 'anomaly')]:
            ids = [s for s in query if samples[s]['label'] == label]
            clean_correct = [s for s in ids if idx[s, 'clean']['alert'] == bool(label)]
            worst[name][key] = dict(sources=len(ids), clean_correct_sources=len(clean_correct),
                any_condition_error=sum(any(idx[s,c]['alert'] != bool(label) for c in CONDITIONS) for s in ids),
                newly_wrong_source=sum(any(idx[s,c]['alert'] != bool(label) for c in CONDITIONS[1:]) for s in clean_correct))
    paired = []
    for sid, cond in sorted(expected):
        row = dict(id=sid, class_name=samples[sid]['class_name'], label=samples[sid]['label'],
                   condition=cond, both_clean_correct=sid in common)
        for name, idx in indices.items():
            x = idx[sid, cond]
            row.update({name+'_'+k: x[k] for k in ['score', 'threshold', 'alert']})
            row[name+'_new_error'] = idx[sid,'clean']['alert'] == bool(x['label']) and x['alert'] != bool(x['label'])
        paired.append(row)
    # Bind the inspected input-transform implementations; no imports/forwards.
    for rel in ['scripts/space_rtc/run.py', 'scripts/research/acquisition_state.py', 'scripts/space_rtc/compare_baseline.py']:
        read(rel)
    result = dict(status='COMPLETE_A_CACHE_AUDIT', conclusion='NO_ROBUSTNESS_ADVANTAGE_ESTABLISHED',
        strict_matched_input_comparison=False, source_pairs=896, unique_sources=128,
        normal_sources=64, anomaly_sources=64, metrics=metrics, worst_source=worst,
        common_clean_correct=dict(normal_sources=sum(samples[s]['label']==0 for s in common),
            anomaly_sources=sum(samples[s]['label']==1 for s in common), ids=common, metrics=common_metrics,
            limitation='Post-hoc intersection diagnostic; excludes initial failures and is not an independent confirmation cohort.'),
        input_differences=[
            'AnomalyDINO short edge448, aspect preserved, right/bottom patch crop; SPACE bilinear square256.',
            'Perturbations occur after each different resize; sigma1 and +/-12deg do not represent identical original-space operations.',
            'AnomalyDINO perturbs float32 prepared RGB; SPACE gamma rounds to uint8, then blur/rotation also use uint8.',
            'Different feature resolution, image score aggregation, pretrained backbone and target-data training; not an ablation of SPACE modules.',
            'SPACE additionally uses 8 map-normalization normals per class; both use the same 20 threshold-calibration and 4 support identities.'],
        baseline='AnomalyDINO controlled official arm, not four-rotation TTA or acquisition-state candidate',
        new_model_calls=0, new_training_steps=0, new_image_decodes=0, new_GT_decodes=0,
        reviewer='A self-check; no newly delegated B review',
        evidence='Prediction seals, raw source identities, complete source-condition pairing, archived independent evaluation replay and transition conservation checked.',
        inputs_sha256=inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    with (args.out/'paired.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    print(json.dumps({n:metrics[n]['pooled']['perturbed'] for n in indices}))
    print(json.dumps({'common_clean_correct':{n:common_metrics[n]['perturbed'] for n in indices},'worst':worst}))


if __name__ == '__main__':
    main()
