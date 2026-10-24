"""Frozen development replay: calibration ranks, errors and small-defect gates.

Only consumes previously sealed scores and CPU-extracted map readouts/components.
No model inference, parameter search or test-label threshold selection.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def table(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def key(row):
    return row['class_name'], int(row['seed']), row['condition'], row['image']


def rank(values, score):
    return sum(v < score for v in values)


def rank_metrics(labels, scores):
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    pos, neg = s[y], s[~y]
    auc = float(np.mean((pos[:, None] > neg) + .5 * (pos[:, None] == neg)))
    # Group ties at their common threshold, matching sklearn average_precision.
    order = np.argsort(-s, kind='stable')
    yy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
    tp = np.cumsum(yy)[ends]
    ap = float(np.sum(np.diff(np.r_[0, tp]) / len(pos) * tp / (ends + 1)))
    return auc, ap


def self_test():
    for vals in [list(range(50)), [0.] * 50, [0.] * 48 + [2., 2.]]:
        for score in [-1., 0., 2., 48., 49., 50.]:
            assert (rank(vals, score) >= 49) == (score > sorted(vals)[48])
    assert rank_metrics([0, 1], [1, 1]) == (.5, .5)
    assert rank_metrics([0, 1, 1], [0, 1, 2]) == (1., 1.)
    # An improved aggregate cannot erase a newly lost original small hit.
    before, after = np.array([1, 0, 0]), np.array([0, 1, 1])
    assert int(((before == 1) & (after == 0)).sum()) == 1
    print('PASS: strict rank/ties, tied AP/AUROC, gross small-hit loss')


def main(args):
    root, extracted, out = args.root.resolve(), args.extracted.resolve(), args.out.resolve()
    assert not out.exists(), 'Refuse to overwrite an experiment output'
    ppath = root / 'research/outputs/rank_error_bridge_v1/protocol.json'
    protocol = read(ppath)
    hashes = protocol['input_sha256']
    assert all(sha(root / f) == h for f, h in hashes.items()), 'Changed frozen input'
    ext_receipt = read(extracted / 'receipt.json')
    assert str(ext_receipt['status']).startswith('PASS'), ext_receipt['status']
    ext_hashes = {n: sha(extracted / n) for n in ['readouts.json.gz', 'components.json.gz']}
    # Extractor receipt must explicitly bind both portable payloads.
    assert ext_receipt['protocol_sha256'] == sha(ppath)
    assert all(ext_receipt['output_sha256'][n] == h for n, h in ext_hashes.items())
    raw = read(extracted / 'readouts.json.gz')
    extracted_rows = {key(r): r for r in raw}
    assert len(raw) == len(extracted_rows) == 13320
    comps = read(extracted / 'components.json.gz')
    comp_by = defaultdict(list)
    for c in comps:
        assert c['area'] > 0
        assert all(0 <= n <= c['area'] for n in c['hits'].values())
        comp_by[key(c)].append(c)
    source = root / 'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'
    ev = read(source / 'evaluation/index.json')
    eval_by = {(r['class_name'], r['condition'], r['image']): r for r in ev}
    assert len(ev) == len(eval_by) == 3840
    originals = ['AD_P', 'W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion']
    methods = originals + ['HF_top']
    map_name = dict(zip(originals, ['W', 'W', 'H', 'L', 'HF', 'LF']))
    map_name['HF_top'] = 'HF'
    cells, data, cal_by, params_by, group_meta = [], {}, {}, {}, []
    for f in sorted(source.glob('groups/*/scores.json')):
        rows, params = read(f), read(f.with_name('parameters.json'))
        cls, seed = rows[0]['class_name'], rows[0]['seed']
        assert seed in protocol['scope']['seeds']
        cal = [r for r in rows if r['group'] == 'normal_threshold']
        assert len(cal) == 50 and len({r['image'] for r in cal}) == 50
        top_par = params['arms']['HiFusion']['top']
        assert top_par['iqr'] > 0
        for r in rows:
            er = extracted_rows[key(r)]
            assert r['group'] == er['group']
            r['scores']['HF_top'] = (er['maps']['HF']['top'] - top_par['median']) / top_par['iqr']
        thresholds = {m: sorted(r['scores'][m] for r in cal)[48] for m in methods}
        for m in originals:
            assert thresholds[m] == params['arms'][m]['threshold']
        cal_by[cls, seed] = cal
        params_by[cls, seed] = thresholds
        group_meta.append(dict(class_name=cls, seed=seed, thresholds=thresholds,
                               threshold_ids=[r['image'] for r in cal]))
        for cond in protocol['scope']['conditions']:
            rr = [r for r in rows if r['group'] == 'test' and r['condition'] == cond]
            for r in rr:
                k = key(r)
                assert k not in data
                e = eval_by[cls, cond, r['image']]
                cc = comp_by[k]
                assert bool(cc) == bool(e['mask448_pixels'])
                assert sum(c['area'] for c in cc) == e['mask448_pixels']
                small = [c for c in cc if c['area'] <= 196]
                data[k] = dict(row=r, label=int(e['label']), small=small,
                               only_small=bool(cc) and len(small) == len(cc), comps=cc,
                               pred={m: int(r['scores'][m] > thresholds[m]) for m in methods})
                assert all((rank([x['scores'][m] for x in cal], r['scores'][m]) >= 49)
                           == bool(data[k]['pred'][m]) for m in methods)
            y = [data[key(r)]['label'] for r in rr]
            assert sum(y) == 100
            for m in methods:
                ds = [data[key(r)] for r in rr]
                pred = np.array([d['pred'][m] for d in ds], bool)
                labels = np.array(y, bool)
                auc, ap = rank_metrics(y, [r['scores'][m] for r in rr])
                sm = np.array([bool(d['small']) for d in ds])
                only = np.array([d['only_small'] for d in ds])
                smalls = [(d, c) for d in ds for c in d['small']]
                hits = [c['hits'][map_name[m]] for d, c in smalls]
                cells.append(dict(class_name=cls, seed=seed, condition=cond, method=m,
                    TP=int((pred & labels).sum()), FP=int((pred & ~labels).sum()),
                    FN=int((~pred & labels).sum()), TN=int((~pred & ~labels).sum()),
                    recall=float(pred[labels].mean()), fpr=float(pred[~labels].mean()),
                    auroc=auc, ap=ap, small_images=int(sm.sum()), small_image_TP=int(pred[sm].sum()),
                    small_recall=float(pred[sm].mean()) if sm.any() else None,
                    only_small_images=int(only.sum()), only_small_TP=int(pred[only].sum()),
                    small_components=len(smalls), small_hits=sum(h > 0 for h in hits),
                    small_coverage_sum=sum(h / c['area'] for h, (d, c) in zip(hits, smalls)),
                    gated_small_hits=sum(d['pred'][m] and c['hits'][map_name[m]] > 0 for d, c in smalls),
                    gated_small_coverage_sum=sum(d['pred'][m] * c['hits'][map_name[m]] / c['area'] for d, c in smalls)))
    assert len(data) == 11520 and len(cells) == 504
    # Reproduce all published original image confusion matrices and rank metrics.
    old = list(csv.DictReader((source / 'evaluation/results/image_metrics.csv').open()))
    lookup = {(c['class_name'], c['seed'], c['condition'], c['method']): c for c in cells}
    for c in old:
        new = lookup[c['class_name'], int(c['seed']), c['condition'], c['arm']]
        for metric in ['TP', 'FP', 'FN', 'TN', 'recall', 'fpr', 'auroc', 'ap']:
            assert abs(new[metric] - float(c[metric])) < 1e-10, (c, metric)
    old_pixels = list(csv.DictReader((source / 'evaluation/results/pixel_metrics.csv').open()))
    map_to_method = dict(zip(['W', 'H', 'L', 'HF', 'LF'], ['W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion']))
    for c in old_pixels:
        new = lookup[c['class_name'], int(c['seed']), c['condition'], map_to_method[c['arm']]]
        counts = json.loads(c['counts'])
        assert new['small_components'] == counts['small_n']
        assert new['small_hits'] == counts['small_hit']
        assert abs(new['small_coverage_sum'] - counts['small_coverage']) < 1e-9
    changes, orderings, lost = [], [], []
    for base, cand in protocol['diagnostics']['pairs']:
        for k, d in sorted(data.items()):
            cls, seed, cond, image = k
            r, a, b = d['row'], d['pred'][base], d['pred'][cand]
            ca = cal_by[cls, seed]
            flags_a = [c['scores'][base] < r['scores'][base] for c in ca]
            flags_b = [c['scores'][cand] < r['scores'][cand] for c in ca]
            entered = [c['image'] for c, x, z in zip(ca, flags_a, flags_b) if z and not x]
            left = [c['image'] for c, x, z in zip(ca, flags_a, flags_b) if x and not z]
            ties_a = [c['image'] for c in ca if c['scores'][base] == r['scores'][base]]
            ties_b = [c['image'] for c in ca if c['scores'][cand] == r['scores'][cand]]
            assert sum(flags_b) - sum(flags_a) == len(entered) - len(left)
            label = d['label']
            state = lambda p: ('TP' if p else 'FN') if label else ('FP' if p else 'TN')
            changes.append(dict(class_name=cls, seed=seed, condition=cond, image=image,
                baseline=base, candidate=cand, label=label, has_small=int(bool(d['small'])),
                baseline_score=r['scores'][base], candidate_score=r['scores'][cand],
                baseline_threshold=params_by[cls, seed][base], candidate_threshold=params_by[cls, seed][cand],
                baseline_rank=sum(flags_a), candidate_rank=sum(flags_b), baseline_prediction=a,
                candidate_prediction=b, transition=state(a) + '_to_' + state(b),
                baseline_calibration_ties=len(ties_a), candidate_calibration_ties=len(ties_b),
                baseline_tied_ids=ties_a if a != b else [], candidate_tied_ids=ties_b if a != b else [],
                entered_calibration_ids=entered if a != b else [],
                left_calibration_ids=left if a != b else [],
                pair_orders_gained=len(entered), pair_orders_lost=len(left)))
            if d['small']:
                for c in d['small']:
                    ha, hb = c['hits'][map_name[base]], c['hits'][map_name[cand]]
                    ga, gb = bool(a and ha > 0), bool(b and hb > 0)
                    if ga != gb:
                        lost.append(dict(class_name=cls, seed=seed, condition=cond, image=image,
                            baseline=base, candidate=cand, component_id=c['component_id'], area=c['area'],
                            change='lost' if ga else 'recovered', baseline_hit_pixels=ha, candidate_hit_pixels=hb))
        for cls, seed in cal_by:
            for cond in protocol['scope']['conditions']:
                ds = [d for k, d in data.items() if k[:3] == (cls, seed, cond)]
                neg = [d for d in ds if not d['label']]
                for d in ds:
                    if not d['label']:
                        continue
                    sa, sb = d['row']['scores'][base], d['row']['scores'][cand]
                    oa = np.array([(sa > n['row']['scores'][base]) + .5 * (sa == n['row']['scores'][base]) for n in neg])
                    ob = np.array([(sb > n['row']['scores'][cand]) + .5 * (sb == n['row']['scores'][cand]) for n in neg])
                    states = {'lose': 0., 'tie': .5, 'win': 1.}
                    transitions = {x+'_to_'+z: int(((oa == va) & (ob == vb)).sum())
                                   for x, va in states.items() for z, vb in states.items()}
                    assert sum(transitions.values()) == len(neg)
                    assert sum(transitions[x+'_to_'+z] * (vb-va)
                               for x, va in states.items() for z, vb in states.items()) == float((ob-oa).sum())
                    orderings.append(dict(class_name=cls, seed=seed, condition=cond, image=d['row']['image'],
                        baseline=base, candidate=cand, normal_count=len(neg),
                        improved_pairs=int((ob > oa).sum()), worsened_pairs=int((ob < oa).sum()),
                        baseline_concordance=float(oa.sum()), candidate_concordance=float(ob.sum()), **transitions))
    summaries = []
    for scope in ['all4'] + protocol['scope']['conditions']:
        for m in methods:
            rr = [c for c in cells if c['method'] == m and (scope == 'all4' or c['condition'] == scope)]
            small_n = sum(c['small_components'] for c in rr)
            small_i = sum(c['small_images'] for c in rr)
            only_i = sum(c['only_small_images'] for c in rr)
            summaries.append(dict(scope=scope, method=m, cells=len(rr),
                **{f: float(np.mean([c[f] for c in rr])) for f in ['recall', 'fpr', 'auroc', 'ap']},
                **{f: sum(c[f] for c in rr) for f in ['TP', 'FP', 'FN', 'TN']},
                small_image_recall=sum(c['small_image_TP'] for c in rr)/small_i if small_i else None,
                only_small_image_recall=sum(c['only_small_TP'] for c in rr)/only_i if only_i else None,
                gated_small_hit_rate=sum(c['gated_small_hits'] for c in rr)/small_n if small_n else None,
                small_component_count=small_n))
    sl = {(r['scope'], r['method']): r for r in summaries}
    cand_changes = [c for c in changes if c['candidate'] == 'HF_top']
    new_small_fn = [c for c in cand_changes if c['label'] and c['has_small'] and c['transition'] == 'TP_to_FN']
    small_losses = [c for c in lost if c['candidate'] == 'HF_top' and c['change'] == 'lost']
    gates = {'total_FP_reduced': sl['all4', 'HF_top']['FP'] < sl['all4', 'HiFusion']['FP'],
             'each_condition_FPR_protected': all(sl[c, 'HF_top']['fpr'] <= sl[c, 'HiFusion']['fpr'] + 1e-12 for c in protocol['scope']['conditions']),
             'each_condition_recall_protected': all(sl[c, 'HF_top']['recall'] >= sl[c, 'HiFusion']['recall'] - 1e-12 for c in protocol['scope']['conditions']),
             'no_new_small_image_FN': not new_small_fn,
             'no_original_gated_small_hits_lost': not small_losses}
    # Paired bootstrap: identical original-image weights across seeds/conditions.
    rng = np.random.default_rng(protocol['bootstrap']['seed'])
    draws = protocol['bootstrap']['draws']
    weights = {}
    for cls in protocol['scope']['classes']:
        for label in [0, 1]:
            ids = sorted({k[3] for k, d in data.items() if k[0] == cls and d['label'] == label})
            ww = rng.multinomial(len(ids), np.repeat(1/len(ids), len(ids)), size=draws)
            weights.update({im: ww[:, i] for i, im in enumerate(ids)})
    intervals = []
    for scope in ['all4'] + protocol['scope']['conditions']:
        selected = [(k, d) for k, d in data.items() if scope == 'all4' or k[2] == scope]
        estimators = {}
        for label, metric in [(0, 'macro_fpr_delta'), (1, 'macro_recall_delta')]:
            vals = []
            for cls in protocol['scope']['classes']:
                rr = [(k, d) for k, d in selected if k[0] == cls and d['label'] == label]
                den = sum(weights[k[3]] for k, d in rr)
                num = sum(weights[k[3]] * (d['pred']['HF_top'] - d['pred']['HiFusion']) for k, d in rr)
                vals.append(num / den)
            estimators[metric] = np.mean(vals, axis=0)
        for metric in ['small_image_recall_delta', 'gated_small_hit_rate_delta']:
            den = np.zeros(draws); num = np.zeros(draws)
            for k, d in selected:
                if not d['small']:
                    continue
                n = 1 if metric == 'small_image_recall_delta' else len(d['small'])
                hit = 1 if metric == 'small_image_recall_delta' else sum(c['hits']['HF'] > 0 for c in d['small'])
                den += weights[k[3]] * n
                num += weights[k[3]] * hit * (d['pred']['HF_top'] - d['pred']['HiFusion'])
            assert (den > 0).all()
            estimators[metric] = num / den
        for metric, values in estimators.items():
            lo, hi = np.quantile(values, [.025, .975])
            intervals.append(dict(scope=scope, metric=metric, lower=float(lo), upper=float(hi), unit='fraction',
                aggregation='class macro' if metric.startswith('macro') else 'pooled repeated image/component judgments; original-image cluster weights'))
    out.mkdir(parents=True)
    table(out/'cells.csv', cells)
    table(out/'summary.csv', summaries)
    table(out/'paired_images.csv.gz', changes)
    table(out/'anomaly_normal_orderings.csv.gz', orderings)
    table(out/'small_component_changes.csv.gz', lost)
    table(out/'paired_intervals.csv', intervals)
    save(out/'calibration.json', group_meta)
    save(out/'receipt.json', dict(status='COMPLETE_VERIFIED_REPLAY',
        screen='PASS_DESCRIPTIVE_SCREEN' if all(gates.values()) else 'NO_GO', gates=gates,
        protocol_sha256=sha(ppath), analyzer_sha256=sha(__file__), extractor_receipt_sha256=sha(extracted/'receipt.json'),
        extracted_payload_sha256=ext_hashes, original_image_cells_verified=len(old), test_decisions=11520,
        original_small_component_cells_verified=len(old_pixels),
        unique_test_images=len({k[3] for k in data}), new_small_image_miss_decisions=len(new_small_fn),
        new_small_image_miss_unique_images=len({r['image'] for r in new_small_fn}),
        lost_gated_small_component_decisions=len(small_losses),
        zero_visible_anomaly_condition_images=sum(r['label'] and r['mask448_pixels'] == 0 for r in ev),
        transformed_native_disappeared_components=sum(r['transformed_native_disappeared_components'] for r in ev),
        input_sha256=hashes, output_sha256={f.name:sha(f) for f in sorted(out.iterdir())},
        limitations=protocol['limits'] + ['All observations reuse development images; bootstrap is conditional on calibration and selection.',
            'The any-small image subset includes mixed large/small defects. Components are measured in transformed 448 geometry; native disappearance is separate.',
            'Rank witnesses are algebraic paired crossings, not proven physical causes. No test-label tuning.']))
    print(json.dumps({'status':'COMPLETE_VERIFIED_REPLAY', 'gates':gates,
                      'new_small_image_miss_decisions':len(new_small_fn), 'lost_small_component_decisions':len(small_losses)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--extracted', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        assert args.root and args.extracted and args.out
        main(args)
