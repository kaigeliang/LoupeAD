#!/usr/bin/env python3
"""Read-only CPU diagnosis of already-exposed B1 development scores/counts.

No detector, threshold, width or weight is selected. Same-FPR ROC numbers are
explicitly post-hoc diagnostic upper envelopes, never deployable thresholds.
Input identities come from the frozen B1 protocol. No map reconstruction or
GPU imports. Run from a frozen source commit and choose a NEW output directory.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

PROTOCOL_SHA = '42f8c8f5b68d26856a5807a2494830f3ecc2265a9c683dd6fbe1489a4af13259'
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
ARMS = ('HiFusion', 'BoundaryWhole', 'W_same_readout', 'LoFusion')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write_csv(p, rows):
    with Path(p).open('w', newline='') as f:
        writer = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def q(x, p):
    x = sorted(x)
    position = (len(x) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return x[lo] + (x[hi] - x[lo]) * (position - lo)


def auc(rows):
    pos = [x['score'] for x in rows if x['label']]
    neg = [x['score'] for x in rows if not x['label']]
    correct = sum((a > n) + .5 * (a == n) for a in pos for n in neg)
    return correct / (len(pos) * len(neg))


def ap(rows):
    # Exact grouped ties, equivalent to non-interpolated average precision.
    npos = sum(r['label'] for r in rows)
    tp = fp = area = 0
    by_score = {}
    for row in rows:
        by_score.setdefault(row['score'], []).append(row)
    for score in sorted(by_score, reverse=True):
        group = by_score[score]
        added = sum(x['label'] for x in group)
        tp += added
        fp += len(group) - added
        area += added / npos * tp / (tp + fp)
    return area


def fpr_envelope(rows, cap=.05):
    """Reports NO chosen threshold. Uses test labels for description only."""
    pos = [x['score'] for x in rows if x['label']]
    neg = [x['score'] for x in rows if not x['label']]
    best = 0
    for tau in sorted(set(x['score'] for x in rows)):
        if sum(x > tau for x in neg) / len(neg) <= cap:
            best = max(best, sum(x > tau for x in pos))
    return best / len(pos)


def rank_score(rows, labels):
    require(len(rows) == 160 and len({r['image'] for r in rows}) == 160, 'Test cell identity')
    for row in rows:
        row['label'] = labels[row['image']]
        row['positive'] = row['score'] > row['threshold']
    require(sum(r['label'] for r in rows) == 100, 'Expected 100 anomalies and 60 normals')
    return {r['image']: r for r in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    start = time.time()
    root = args.repo.resolve()
    entry = root / 'research/outputs/p3_crop_boundary_v1'
    frozen = entry / 'member_b/b1_protocol.json'
    require(sha(frozen) == PROTOCOL_SHA, 'Frozen B1 protocol identity changed')
    protocol = read(frozen)
    for name, digest in protocol['input_sha256'].items():
        require(sha(root / name) == digest, f'Frozen input changed: {name}')
    require(not args.out.exists(), 'Output exists; refuse overwrite')
    evidence = entry / 'evidence'
    gt = {(r['condition'], r['image']): r for r in read(evidence / 'crop6_v1/evaluation/index.json')
          if r['class_name'] == 'capsules'}
    require(len(gt) == 640, 'GT index incomplete')
    boundary_params = read(evidence / 'crop6_boundary_foreground_v1/map_results/capsules_parameters.json')
    boundary = {}
    for row in csv.DictReader((evidence / 'crop6_boundary_foreground_v1/map_results/capsules_predictions.csv').open()):
        seed = int(row['seed'])
        for field in ('edge_GT_pixels', 'edge_TP_pixels', 'all_GT_pixels', 'all_TP_pixels', 'label'):
            row[field] = int(row[field])
        row['score'], row['threshold'] = float(row['score']), float(row['threshold'])
        require(row['positive'] in ('True', 'False'), 'Invalid boolean')
        row['positive'] = row['positive'] == 'True'
        require(row['positive'] == (row['score'] > row['threshold']), 'Decision mismatch')
        require(row['label'] == gt[row['condition'], row['image']]['label'], 'Label mismatch')
        require(row['all_GT_pixels'] == gt[row['condition'], row['image']]['mask448_pixels'], 'GT count mismatch')
        require(abs(row['threshold'] - boundary_params[f"{seed}/{row['arm']}"]['threshold']) < 1e-12, 'Threshold mismatch')
        key = seed, row['condition'], row['image'], row['arm']
        require(key not in boundary, 'Duplicate boundary record')
        boundary[key] = row
    require(len(boundary) == 5760, 'Boundary matrix incomplete')
    metrics, transitions, loc, tails, tail_samples, gate_cases, rank_pairs = [], [], [], [], [], [], []
    for seed in SEEDS:
        group = evidence / f'crop6_v1/groups/capsules_s{seed}'
        scores, params = read(group / 'scores.json'), read(group / 'parameters.json')
        require(len(scores) == 740, 'Source group incomplete')
        for arm in ('HiFusion', 'W_same_readout', 'LoFusion'):
            threshold_rows = sorted((r for r in scores if r['group'] == 'normal_threshold'),
                                    key=lambda r: (r['scores'][arm], r['image']))
            fit_rows = [r for r in scores if r['group'] == 'normal_fit']
            require(len(threshold_rows) == len(fit_rows) == 50, 'Normal budget mismatch')
            tau = params['arms'][arm]['threshold']
            require(abs(threshold_rows[48]['scores'][arm] - tau) < 1e-12, 'Not normal-only rank49')
            tt = [r['scores'][arm] for r in threshold_rows]
            ff = [r['scores'][arm] for r in fit_rows]
            row = dict(seed=seed, arm=arm, threshold=tau, calibration_score_rank45=tt[44],
                       calibration_score_rank48=tt[47], calibration_score_rank49=tt[48],
                       calibration_score_rank50=tt[49], calibration_rank49_minus48=tt[48]-tt[47],
                       calibration_median=q(tt,.5), fit_score_q95=q(ff,.95))
            for component in ('top','max'):
                pp = params['arms'][arm][component]
                row[f'{component}_raw_equivalent_cutoff'] = pp['median'] + tau * pp['iqr']
            tails.append(row)
            for rank, rr in enumerate(threshold_rows, start=1):
                tail_samples.append(dict(seed=seed, arm=arm, rank=rank, image=rr['image'], score=rr['scores'][arm]))
        for condition in CONDITIONS:
            labels = {image: r['label'] for (co, image), r in gt.items() if co == condition}
            cells = {}
            for arm in ARMS:
                if arm == 'BoundaryWhole':
                    records = [dict(boundary[seed, condition, image, arm]) for image in sorted(labels)]
                else:
                    records = [dict(image=r['image'], score=r['scores'][arm], threshold=params['arms'][arm]['threshold'])
                               for r in scores if r['group'] == 'test' and r['condition'] == condition]
                cells[arm] = rank_score(records, labels)
                records = list(cells[arm].values())
                positives = [r for r in records if r['label']]
                normals = [r for r in records if not r['label']]
                tp, fp = sum(r['positive'] for r in positives), sum(r['positive'] for r in normals)
                oracle_recall = fpr_envelope(records)
                row = dict(seed=seed, condition=condition, arm=arm, TP=tp, FP=fp,
                           recall=tp/100, fpr=fp/60, auroc=auc(records), ap=ap(records),
                           fixed_normal_threshold=records[0]['threshold'],
                           descriptive_test_label_recall_at_FPR_le_5pct=oracle_recall,
                           descriptive_gap_to_fixed_recall=oracle_recall-tp/100)
                for label, rr in [('normal',normals),('anomaly',positives)]:
                    margins = [r['score']-r['threshold'] for r in rr]
                    row.update({f'{label}_score_minus_own_threshold_q{int(pp*100)}':q(margins,pp) for pp in (.05,.5,.95)})
                metrics.append(row)
            for comparator in ('HiFusion', 'W_same_readout', 'LoFusion'):
                bb, cc = cells['BoundaryWhole'], cells[comparator]
                for image in sorted(labels):
                    if bb[image]['positive'] != cc[image]['positive']:
                        label = labels[image]
                        br = boundary[seed, condition, image, 'HiFusion']
                        transitions.append(dict(seed=seed, condition=condition, comparator=comparator, image=image,
                                                label=label, transition=('rescued_TP' if bb[image]['positive'] else 'lost_TP') if label
                                                else ('new_FP' if bb[image]['positive'] else 'removed_FP'),
                                                edge_GT_pixels=br['edge_GT_pixels'], all_GT_pixels=br['all_GT_pixels'],
                                                HF_independent_all_TP=br['all_TP_pixels'], HF_independent_edge_TP=br['edge_TP_pixels'],
                                                boundary_margin=bb[image]['score']-bb[image]['threshold'],
                                                comparator_margin=cc[image]['score']-cc[image]['threshold']))
                fixed = broken = 0
                for ai in (i for i in labels if labels[i]):
                    for ni in (i for i in labels if not labels[i]):
                        before = (cc[ai]['score'] > cc[ni]['score']) + .5*(cc[ai]['score'] == cc[ni]['score'])
                        after = (bb[ai]['score'] > bb[ni]['score']) + .5*(bb[ai]['score'] == bb[ni]['score'])
                        fixed += max(0,after-before)
                        broken += max(0,before-after)
                rank_pairs.append(dict(seed=seed, condition=condition, comparator=comparator, normal_anomaly_pairs=6000,
                                       corrected_pair_weight=fixed, newly_wrong_pair_weight=broken,
                                       auroc_delta=(fixed-broken)/6000))
            # Same HF map under the two image gates: denominators never drop.
            all_gt = sum(boundary[seed,condition,i,'HiFusion']['all_GT_pixels'] for i in labels)
            edge_gt = sum(boundary[seed,condition,i,'HiFusion']['edge_GT_pixels'] for i in labels)
            row = dict(seed=seed,condition=condition,all_GT_pixels=all_gt,edge_GT_pixels=edge_gt)
            for detect, name in [('HiFusion','HF'),('BoundaryWhole','hybrid')]:
                for region in ('all','edge'):
                    independent = sum(boundary[seed,condition,i,'HiFusion'][f'{region}_TP_pixels'] for i in labels)
                    emitted = sum(boundary[seed,condition,i,'HiFusion'][f'{region}_TP_pixels'] for i in labels if cells[detect][i]['positive'])
                    row[f'{name}_{region}_independent_TP']=independent
                    row[f'{name}_{region}_end_to_end_TP']=emitted
                    row[f'{name}_{region}_gate_loss_TP']=independent-emitted
            loc.append(row)
            for image in sorted(labels):
                hf, bd = cells['HiFusion'][image], cells['BoundaryWhole'][image]
                if labels[image] and hf['positive'] and not bd['positive']:
                    r = boundary[seed,condition,image,'HiFusion']
                    gate_cases.append(dict(seed=seed,condition=condition,image=image,
                                           lost_image_detection=True, HF_all_TP_pixels=r['all_TP_pixels'],
                                           HF_edge_TP_pixels=r['edge_TP_pixels'],all_GT_pixels=r['all_GT_pixels'],
                                           edge_GT_pixels=r['edge_GT_pixels'],
                                           HF_threshold_already_zero_hits=r['all_TP_pixels']==0))
    args.out.mkdir(parents=True)
    outputs = {'cell_diagnosis.csv':metrics,'paired_decision_causes.csv':transitions,
               'rank_pair_changes.csv':rank_pairs,'normal_calibration_tail.csv':tails,
               'normal_threshold_ranked_ids.csv':tail_samples,'map_gate_accounting.csv':loc,
               'HF_to_hybrid_lost_anomalies.csv':gate_cases}
    for name, rows in outputs.items():
        write_csv(args.out/name,rows)
    receipt = dict(evidence_id='CBB-NEXT-B1-DIAG-001', type='OUR_EXPERIMENT', verification='VERIFIED',
                   scope='CPU descriptive diagnosis of frozen development compact scores and prior thresholded GT/TP counts only',
                   method_status='B1 original NO_GO unchanged; no new detector/threshold/weight/width selected',
                   hypotheses='Ranking, calibration-tail and geometry causes remain distinct; this analysis is not causal intervention.',
                   limitations=['ROC envelope uses already-exposed test labels diagnostically; never an operating threshold.',
                                'Normal fit/calibration IDs unchanged; no new unseen confirmation.',
                                'Across seeds/conditions repeat original-image judgments, not independent samples.',
                                'Zero thresholded TP is not zero ranking/localization information; full maps remain necessary.',
                                'Boundary normal per-image scores were not saved in compact package; no fabricated tail IDs for that arm.',
                                'No full PixelAP/AUPRO/FP burden or component maps recomputed here.'],
                   input_protocol_sha256=PROTOCOL_SHA,input_sha256=protocol['input_sha256'],
                   source_sha256=sha(__file__),repo_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                   python=platform.python_version(),elapsed_seconds=time.time()-start,
                   cells=len(metrics),unique_capsules_test_images=160,
                   HF_to_hybrid_lost_anomaly_judgments=len(gate_cases),
                   lost_anomaly_judgments_with_HF_nonzero_pixel_TP=sum(r['HF_all_TP_pixels']>0 for r in gate_cases),
                   files={name:sha(args.out/name) for name in outputs})
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'out':str(args.out),'cells':len(metrics),'lost_anomaly_judgments':len(gate_cases),
                      'lost_with_nonzero_HF_pixel_TP':receipt['lost_anomaly_judgments_with_HF_nonzero_pixel_TP']}))


if __name__ == '__main__':
    main()
