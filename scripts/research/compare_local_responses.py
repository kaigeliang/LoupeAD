"""Descriptive comparison of identically defined predicted blobs, never a fitter.

GT is used only for posthoc eligibility. The fixed-direction AUC is a descriptive
contrast between conditional groups, not detector performance or validation.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROTOCOL_SHA = 'd5391a5d59d913c9398cb4e6e2f1603c50e99704dd51df2d9bb4fd40d8790177'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def readcsv(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row['class_name'], int(row['seed']), row['condition'], row['image']


def auc(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.asarray(pos), np.asarray(neg)
    return float(np.mean((p[:, None] > n) + .5 * (p[:, None] == n)))


def summarize(values):
    if not values:
        return dict(n=0, minimum=None, q25=None, median=None, q75=None, maximum=None)
    quantiles = np.quantile(values, [0., .25, .5, .75, 1.])
    return dict(n=len(values), **dict(zip(['minimum', 'q25', 'median', 'q75', 'maximum'], map(float, quantiles))))


def self_test():
    assert auc([2, 2], [2, 2]) == .5
    assert auc([2], [1]) == 1.
    assert auc([1], [2]) == 0.  # Never flip a negative direction.
    assert auc([], [2]) is None
    assert summarize([])['median'] is None
    assert summarize([1, 5, 9])['median'] == 5
    print('PASS: ties, fixed direction, empty groups, image-median summary')


def main(args):
    root, ext, out = args.root.resolve(), args.extracted.resolve(), args.out.resolve()
    protocol_path = root/'research/outputs/local_response_diagnosis_v1/protocol.json'
    assert digest(protocol_path) == PROTOCOL_SHA
    plan = read(protocol_path)
    assert all(digest(root/p) == h for p, h in plan['input_sha256'].items())
    receipt = read(ext/'receipt.json')
    assert receipt['status'].startswith('PASS') and receipt['protocol_sha256'] == PROTOCOL_SHA
    for name in ['images.json.gz', 'blobs.json.gz', 'matches.json.gz']:
        assert digest(ext/name) == receipt['output_sha256'][name]
    images = read(ext/'images.json.gz')
    blobs = read(ext/'blobs.json.gz')
    matches = read(ext/'matches.json.gz')
    image_by = {key(r): r for r in images}
    match_by = {key(r): r for r in matches}
    assert len(images) == len(image_by) == 13320
    assert len(matches) == len(match_by) == 11520
    blob_by = defaultdict(list)
    for b in blobs:
        assert key(b) in image_by
        assert all(v is None or np.isfinite(v) for v in b['features'].values())
        blob_by[key(b)].append(b)
    prior = root/'research/outputs/rank_error_bridge_v1'
    old_components = defaultdict(dict)
    for c in read(prior/'map_extract/components.json.gz'):
        old_components[key(c)][c['component_id']] = c['area']
    pairs = [r for r in readcsv(prior/'results/paired_images.csv.gz')
             if r['baseline']=='HiFusion' and r['candidate']=='HF_top']
    pp = {key(r): r for r in pairs}
    assert len(pp) == len(pairs) == 11520 and set(pp) == set(match_by)
    failed = {k for k, r in pp.items() if r['transition']=='TP_to_FN' and r['has_small']=='1'}
    failure_ids = {k[3] for k in failed}
    assert len(failed)==242 and len(failure_ids)==64
    features = plan['primary_diagnosis']['features']
    assert all(set(b['features']) == set(features) for b in blobs)
    groups = ['normal_FP', 'normal_TN', 'all_HF_positive_small', 'failure242_small',
              'failure64_all_HF_positive_small', 'HF_positive_large_only', 'HF_positive_off_GT']
    observation, labels, population = [], [], defaultdict(list)
    for k, row in pp.items():
        im = image_by[k]
        bb = blob_by[k]
        assert len(bb) == im['blob_count']
        assert len({b['blob_id'] for b in bb}) == len(bb)
        gt = match_by[k]
        gt_by = {g['component_id']: g for g in gt['gt_components']}
        assert len(gt_by)==len(gt['gt_components'])
        assert {i:g['area'] for i,g in gt_by.items()}==old_components[k]
        assert all(g['area']>0 and bool(g['small'])==(g['area']<=196) for g in gt_by.values())
        gt_ids = set(gt_by)
        bm = {b['blob_id']: b for b in gt['blob_matches']}
        assert set(bm) == {b['blob_id'] for b in bb}
        eligible = {}
        for b in bb:
            mm = bm[b['blob_id']]
            inter = mm['gt_intersections']
            assert all(x['component_id'] in gt_ids and 0 < x['overlap_pixels'] <= x['area'] for x in inter)
            assert len({x['component_id'] for x in inter})==len(inter)
            assert all(x['area']==gt_by[x['component_id']]['area'] and x['small']==gt_by[x['component_id']]['small'] for x in inter)
            assert sum(x['overlap_pixels'] for x in inter)<=b['features']['area']
            has_small = any(x['small'] for x in inter)
            has_large = any(not x['small'] for x in inter)
            eligible[b['blob_id']] = (has_small, has_large)
            labels.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],blob_id=b['blob_id'],
                label=int(row['label']),original_HF_prediction=int(row['baseline_prediction']),
                failed242=int(k in failed),within64=int(k[3] in failure_ids),
                overlaps_small=int(has_small),overlaps_large=int(has_large),
                gt_overlap_pixels=sum(x['overlap_pixels'] for x in inter),
                small_gt_overlap_pixels=sum(x['overlap_pixels'] for x in inter if x['small']),
                peak_gt_component_id=mm.get('peak_gt_component_id'),
                is_small_peak=mm.get('is_small_peak')))
        y, pred = int(row['label']), int(row['baseline_prediction'])
        for group in groups:
            if group == 'normal_FP':
                included = y==0 and pred==1
                chosen = bb
            elif group == 'normal_TN':
                included = y==0 and pred==0
                chosen = bb
            elif group in ['all_HF_positive_small','failure242_small','failure64_all_HF_positive_small']:
                included = y==1 and pred==1 and row['has_small']=='1'
                included &= (k in failed if group=='failure242_small' else k[3] in failure_ids if group=='failure64_all_HF_positive_small' else True)
                chosen = [b for b in bb if eligible[b['blob_id']][0]]
            else:
                included = y==1 and pred==1
                if group=='HF_positive_large_only':
                    chosen = [b for b in bb if not eligible[b['blob_id']][0] and eligible[b['blob_id']][1]]
                else:
                    chosen = [b for b in bb if not any(eligible[b['blob_id']])]
            if not included:
                continue
            population[group].append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],
                pixel_empty=len(bb)==0,eligible_blobs=len(chosen),
                mixed_small_large_blobs=sum(all(eligible[b['blob_id']]) for b in chosen)))
            medians = {}
            for feature in features:
                values = [b['features'][feature] for b in chosen if b['features'][feature] is not None]
                medians[feature] = float(np.median(values)) if values else None
            observation.append(dict(group=group,class_name=k[0],seed=k[1],condition=k[2],image=k[3],
                eligible_blobs=len(chosen),**medians))
    coverage, distributions, contrasts = [], [], []
    for cls in plan['scope']['classes']:
        for cond in plan['scope']['conditions']:
            for seed in ['pooled',17,29,43]:
                scoped = lambda r:r['class_name']==cls and r['condition']==cond and (seed=='pooled' or r['seed']==seed)
                by_group = {}
                for group in groups:
                    rr = [r for r in observation if r['group']==group and scoped(r)]
                    nn = [r for r in population[group] if scoped(r)]
                    by_group[group] = rr
                    coverage.append(dict(class_name=cls,condition=cond,seed=seed,group=group,
                        observations=len(nn),unique_images=len({r['image'] for r in nn}),
                        pixel_empty=sum(r['pixel_empty'] for r in nn),no_eligible_blob=sum(r['eligible_blobs']==0 for r in nn),
                        eligible_blobs=sum(r['eligible_blobs'] for r in nn),mixed_small_large_blobs=sum(r['mixed_small_large_blobs'] for r in nn)))
                    for feature in features:
                        valid = [r for r in rr if r[feature] is not None]
                        distributions.append(dict(class_name=cls,condition=cond,seed=seed,group=group,feature=feature,
                            unique_images=len({r['image'] for r in valid}),invalid_observations=len(rr)-len(valid),
                            **summarize([r[feature] for r in valid])))
                for defect_group in ['all_HF_positive_small','failure242_small','failure64_all_HF_positive_small']:
                    for feature in features:
                        pos=[r[feature] for r in by_group[defect_group] if r[feature] is not None]
                        neg=[r[feature] for r in by_group['normal_FP'] if r[feature] is not None]
                        contrasts.append(dict(class_name=cls,condition=cond,seed=seed,defect_group=defect_group,
                            normal_group='normal_FP',feature=feature,defect_observations=len(pos),normal_observations=len(neg),
                            directional_auc=auc(pos,neg),direction='larger predicts matched small defect; no sign selection'))
    assert not out.exists(), 'Refuse to overwrite analysis output'
    out.mkdir(parents=True)
    writecsv(out/'image_feature_medians.csv.gz',observation)
    writecsv(out/'blob_gt_labels.csv.gz',labels)
    writecsv(out/'group_coverage.csv',coverage)
    writecsv(out/'feature_distributions.csv',distributions)
    writecsv(out/'feature_contrasts.csv',contrasts)
    result=dict(status='COMPLETE_DESCRIPTIVE_LOCAL_RESPONSE_COMPARISON',protocol_sha256=PROTOCOL_SHA,
        analyzer_sha256=digest(__file__),extractor_receipt_sha256=digest(ext/'receipt.json'),
        features=features,images=13320,test_observations=11520,blobs=len(blobs),
        blob_population_by_role={g:sum(image_by[key(b)]['group']==g for b in blobs) for g in ['normal_fit','normal_threshold','test']},
        test_blob_labels=len(labels),
        class_condition_seed_groups=96,feature_contrasts=len(contrasts),group_coverage_rows=len(coverage),
        failure242=242,failure64=64,method_fitted=False,feature_or_sign_selected=False,
        input_sha256=plan['input_sha256'],output_sha256={f.name:digest(f) for f in sorted(out.iterdir())},
        limits=plan['limits']+['GT-overlap eligibility favors large blobs; image-level medians reduce region multiplicity but do not remove this selection bias.',
            'Normal-FP versus matched-small descriptive AUC conditions on old errors, localization and repeated observations, not unseen detection performance.',
            'Pooled-seed descriptive AUC includes cross-reference-seed image pairs; separate per-seed values are retained.',
            'Empty or all-invalid groups have null AUC. No p-value or independence claim.'])
    (out/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','blobs','feature_contrasts','method_fitted']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--extracted',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    else:
        assert a.root and a.extracted and a.out
        main(a)
