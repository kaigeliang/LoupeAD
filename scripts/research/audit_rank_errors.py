#!/usr/bin/env python3
"""Independent stdlib audit of frozen rank/error replay; no producer imports.

Recomputes all saved decisions, cells, summaries, rank witnesses, ordering
transitions and small-component changes. Does not reconstruct pixel maps or
bootstrap sampling; those boundaries are explicit in the audit receipt.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

ORIGINALS = ('AD_P', 'W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion')
METHODS = ORIGINALS + ('HF_top',)
MAP = dict(zip(METHODS, ('W', 'W', 'H', 'L', 'HF', 'LF', 'HF')))
PREFIX = 'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def rows(path):
    path = Path(path)
    with (gzip.open(path, 'rt', newline='') if path.suffix == '.gz' else path.open(newline='')) as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return row['class_name'], int(row['seed']), row['condition'], row['image']


def indexed(items, fn):
    result = {}
    for item in items:
        k = fn(item)
        require(k not in result, 'Duplicate identity: ' + repr(k))
        result[k] = item
    return result


def near(actual, expected, label, atol=1e-10):
    if expected is None:
        require(actual in ('', None), 'Expected null: ' + label)
    else:
        require(math.isfinite(float(actual)) and math.isfinite(float(expected)), 'Nonfinite: ' + label)
        require(abs(float(actual) - float(expected)) <= atol, 'Mismatch ' + label + ': ' + str((actual, expected)))


def fields(actual, expected, label):
    for key, value in expected.items():
        require(key in actual, 'Missing field ' + label + '/' + key)
        if isinstance(value, str):
            require(actual[key] == value, 'String mismatch ' + label + '/' + key)
        else:
            near(actual[key], value, label + '/' + key)


def rank_metrics(items):
    """Group-by-score AP, and direct anomaly/normal concordance AUROC."""
    positive = [s for y, s in items if y]
    negative = [s for y, s in items if not y]
    require(positive and negative, 'Both labels required')
    auc = math.fsum((a > n) + 0.5 * (a == n) for a in positive for n in negative) / (len(positive) * len(negative))
    buckets = defaultdict(lambda: [0, 0])
    for y, score in items:
        buckets[score][int(bool(y))] += 1
    tp = fp = 0
    terms = []
    for score in sorted(buckets, reverse=True):
        negatives, positives = buckets[score]
        tp += positives
        fp += negatives
        terms.append((positives / len(positive)) * tp / (tp + fp))
    return auc, math.fsum(terms)


def order_state(a, b):
    return 'win' if a > b else 'lose' if a < b else 'tie'


def audit(root, extracted, results, output):
    start = time.perf_counter()
    root, extracted, results, output = map(lambda p: Path(p).resolve(), (root, extracted, results, output))
    require(not output.exists(), 'Never overwrite audit receipt')
    protocol_path = root / 'research/outputs/rank_error_bridge_v1/protocol.json'
    protocol, ext, receipt = load(protocol_path), load(extracted/'receipt.json'), load(results/'receipt.json')
    protocol_hash = digest(protocol_path)
    require(ext['status'] == 'PASS_FROZEN_MAP_EXTRACTION', 'Extraction did not pass')
    require(receipt['status'] == 'COMPLETE_VERIFIED_REPLAY', 'Analysis did not complete')
    require(ext['protocol_sha256'] == receipt['protocol_sha256'] == protocol_hash, 'Protocol identity mismatch')
    require(receipt['input_sha256'] == protocol['input_sha256'], 'Different frozen input manifest')
    require(receipt['extractor_receipt_sha256'] == digest(extracted/'receipt.json'), 'Extraction receipt mismatch')
    require(receipt['analyzer_sha256'] == digest(root/'scripts/research/analyze_rank_errors.py'), 'Analyzer source mismatch')
    require(ext['extractor_sha256'] == digest(root/'scripts/research/extract_rank_error_maps.py'), 'Extractor source mismatch')
    bindings_checked = 0
    for name, expected in protocol['input_sha256'].items():
        require(digest(root/name) == expected, 'Frozen input mismatch: ' + name)
        require(name.startswith(PREFIX), 'Unknown frozen input root')
        remote_path = str(Path(ext['root']) / name[len(PREFIX):])
        require(ext['source_sha256'][remote_path] == expected, 'Extraction source binding mismatch: ' + name)
        bindings_checked += 1
    source = root/PREFIX
    require(ext['source_receipt_sha256'] == digest(source/'score_receipt.json'), 'Source root receipt mismatch')
    for name in ('readouts.json.gz', 'components.json.gz'):
        actual = digest(extracted/name)
        require(actual == ext['output_sha256'][name] == receipt['extracted_payload_sha256'][name], 'Payload mismatch: ' + name)
    expected_outputs = {'cells.csv', 'summary.csv', 'paired_images.csv.gz', 'anomaly_normal_orderings.csv.gz',
                        'small_component_changes.csv.gz', 'paired_intervals.csv', 'calibration.json'}
    require(set(receipt['output_sha256']) == expected_outputs, 'Unexpected analysis output manifest')
    for name, expected in receipt['output_sha256'].items():
        require(digest(results/name) == expected, 'Result hash mismatch: ' + name)

    readouts = indexed(load(extracted/'readouts.json.gz'), identity)
    require(len(readouts) == ext['readout_rows'] == 13320, 'Readout coverage')
    components = defaultdict(list)
    component_ids = set()
    component_rows = load(extracted/'components.json.gz')
    for row in component_rows:
        k = identity(row)
        ck = k + (int(row['component_id']),)
        require(ck not in component_ids, 'Duplicate component identity')
        component_ids.add(ck)
        require(isinstance(row['area'], int) and row['area'] > 0, 'Bad component area')
        require(row['small'] == (row['area'] <= 196), 'Small definition changed')
        require(set(row['hits']) == {'W', 'H', 'L', 'HF', 'LF'}, 'Missing component map')
        for arm, hit in row['hits'].items():
            require(isinstance(hit, int) and 0 <= hit <= row['area'], 'Invalid hit pixels')
            near(row['coverage'][arm], hit/row['area'], 'Component coverage', 1e-14)
        components[k].append(row)
    require(len(component_rows) == ext['component_rows'], 'Component coverage')
    evaluation = indexed(load(source/'evaluation/index.json'), lambda r:(r['class_name'],r['condition'],r['image']))
    require(len(evaluation) == 3840, 'Evaluation coverage')
    tests, cals, thresholds, groups = {}, {}, {}, defaultdict(list)
    raw_candidate_decisions = 0
    for cls in protocol['scope']['classes']:
        for seed in protocol['scope']['seeds']:
            folder = source/'groups'/f'{cls}_s{seed}'
            original = load(folder/'scores.json')
            parameters = load(folder/'parameters.json')
            normal = [r for r in original if r['group'] == 'normal_threshold']
            require(len(normal) == 50 and len({r['image'] for r in normal}) == 50, 'Threshold normal identity')
            top_fit = parameters['arms']['HiFusion']['top']
            require(top_fit['iqr'] > 0, 'Nonpositive IQR')
            vectors = {}
            for row in original:
                k = identity(row)
                require(k in readouts and readouts[k]['group'] == row['group'], 'Readout identity mismatch')
                score = dict(row['scores'])
                score['HF_top'] = (readouts[k]['maps']['HF']['top'] - top_fit['median']) / top_fit['iqr']
                require(set(score) == set(METHODS) and all(math.isfinite(v) for v in score.values()), 'Invalid scores')
                vectors[k] = score
            cals[cls,seed] = [(r['image'], vectors[identity(r)]) for r in normal]
            threshold = {m: sorted(scores[m] for _, scores in cals[cls,seed])[48] for m in METHODS}
            raw_top_threshold = sorted(readouts[identity(r)]['maps']['HF']['top'] for r in normal)[48]
            thresholds[cls,seed] = threshold
            for m in ORIGINALS:
                require(threshold[m] == parameters['arms'][m]['threshold'], 'Original threshold mismatch')
            for row in original:
                if row['group'] != 'test':
                    continue
                k = identity(row)
                require(k not in tests, 'Duplicate test identity')
                truth = evaluation[cls,row['condition'],row['image']]
                require(truth['label'] in (0,1), 'Invalid label')
                cc = components[k]
                require(sum(c['area'] for c in cc) == truth['mask448_pixels'], 'GT component area mismatch')
                require(truth['label'] or not cc, 'Normal image has components')
                small = [c for c in cc if c['area'] <= 196]
                scores = vectors[k]
                pred = {m: int(scores[m] > threshold[m]) for m in METHODS}
                require(pred['HF_top'] == int(readouts[k]['maps']['HF']['top'] > raw_top_threshold), 'Raw top and standardized decision disagree')
                raw_candidate_decisions += 1
                tests[k] = dict(label=int(truth['label']), score=scores, prediction=pred, small=small,
                                only_small=bool(cc) and len(cc)==len(small))
                groups[k[:3]].append(k)
    require(len(tests) == 11520 and len(groups) == 72, 'Test coverage')
    require(set(components).issubset(tests), 'Unexpected component image identity')
    cal_saved = indexed(load(results/'calibration.json'), lambda r:(r['class_name'],int(r['seed'])))
    require(set(cal_saved)==set(cals), 'Calibration coverage')
    for g, pairs in cals.items():
        require(cal_saved[g]['threshold_ids'] == [im for im,_ in pairs], 'Calibration ID order')
        for method in METHODS:
            near(cal_saved[g]['thresholds'][method], thresholds[g][method], 'Calibration threshold', 1e-12)

    expected_cells = {}
    for group, image_keys in groups.items():
        cls,seed,condition = group
        for method in METHODS:
            outcomes = Counter(('TP' if d['prediction'][method] else 'FN') if d['label'] else
                               ('FP' if d['prediction'][method] else 'TN') for d in (tests[k] for k in image_keys))
            auc, ap = rank_metrics([(tests[k]['label'], tests[k]['score'][method]) for k in image_keys])
            small_images = [tests[k] for k in image_keys if tests[k]['small']]
            only_small = [tests[k] for k in image_keys if tests[k]['only_small']]
            region_pairs = [(tests[k],c) for k in image_keys for c in tests[k]['small']]
            stat = dict(TP=outcomes['TP'], FP=outcomes['FP'], FN=outcomes['FN'], TN=outcomes['TN'],
                recall=outcomes['TP']/(outcomes['TP']+outcomes['FN']), fpr=outcomes['FP']/(outcomes['FP']+outcomes['TN']),
                auroc=auc, ap=ap, small_images=len(small_images), small_image_TP=sum(d['prediction'][method] for d in small_images),
                small_recall=sum(d['prediction'][method] for d in small_images)/len(small_images) if small_images else None,
                only_small_images=len(only_small), only_small_TP=sum(d['prediction'][method] for d in only_small),
                small_components=len(region_pairs), small_hits=sum(c['hits'][MAP[method]]>0 for d,c in region_pairs),
                small_coverage_sum=math.fsum(c['hits'][MAP[method]]/c['area'] for d,c in region_pairs),
                gated_small_hits=sum(d['prediction'][method]*(c['hits'][MAP[method]]>0) for d,c in region_pairs),
                gated_small_coverage_sum=math.fsum(d['prediction'][method]*c['hits'][MAP[method]]/c['area'] for d,c in region_pairs))
            expected_cells[group+(method,)] = stat
    saved_cells = indexed(rows(results/'cells.csv'), lambda r:(r['class_name'],int(r['seed']),r['condition'],r['method']))
    require(set(saved_cells) == set(expected_cells) and len(saved_cells)==504, 'Cell coverage')
    for k, expected in expected_cells.items():
        fields(saved_cells[k],expected,'cell/'+str(k))
    old_images = rows(source/'evaluation/results/image_metrics.csv')
    for row in old_images:
        expected=expected_cells[row['class_name'],int(row['seed']),row['condition'],row['arm']]
        fields(row,{k:expected[k] for k in ('TP','FP','FN','TN','recall','fpr','auroc','ap')},'old image')
    old_pixels = rows(source/'evaluation/results/pixel_metrics.csv')
    map_method = {'W':'W_same_readout','H':'HiCrop','L':'LoCrop','HF':'HiFusion','LF':'LoFusion'}
    for row in old_pixels:
        expected=expected_cells[row['class_name'],int(row['seed']),row['condition'],map_method[row['arm']]]
        prior=json.loads(row['counts'])
        near(expected['small_components'],prior['small_n'],'old small n')
        near(expected['small_hits'],prior['small_hit'],'old small hits')
        near(expected['small_coverage_sum'],prior['small_coverage'],'old small coverage',1e-9)

    expected_summaries={}
    for scope in ['all4']+protocol['scope']['conditions']:
        for method in METHODS:
            cs=[c for k,c in expected_cells.items() if k[3]==method and (scope=='all4' or k[2]==scope)]
            ns=sum(c['small_components'] for c in cs);ni=sum(c['small_images'] for c in cs);no=sum(c['only_small_images'] for c in cs)
            expected_summaries[scope,method]=dict(cells=len(cs),
                **{f:math.fsum(c[f] for c in cs)/len(cs) for f in ('recall','fpr','auroc','ap')},
                **{f:sum(c[f] for c in cs) for f in ('TP','FP','FN','TN')},
                small_image_recall=sum(c['small_image_TP'] for c in cs)/ni if ni else None,
                only_small_image_recall=sum(c['only_small_TP'] for c in cs)/no if no else None,
                gated_small_hit_rate=sum(c['gated_small_hits'] for c in cs)/ns if ns else None,small_component_count=ns)
    summaries=indexed(rows(results/'summary.csv'),lambda r:(r['scope'],r['method']))
    require(set(summaries)==set(expected_summaries),'Summary coverage')
    for k,v in expected_summaries.items():fields(summaries[k],v,'summary/'+str(k))

    def pair_key(row):return identity(row)+(row['baseline'],row['candidate'])
    paired=indexed(rows(results/'paired_images.csv.gz'),pair_key)
    ordering=indexed(rows(results/'anomaly_normal_orderings.csv.gz'),pair_key)
    expected_pair_keys=set();expected_order_keys=set();expected_changes={}
    new_small_fn=[]
    for baseline,candidate in protocol['diagnostics']['pairs']:
        for k,d in tests.items():
            pair=k+(baseline,candidate);expected_pair_keys.add(pair)
            require(pair in paired,'Missing paired image')
            a,b=d['prediction'][baseline],d['prediction'][candidate]
            ca=cals[k[0],k[1]]
            below_a={im for im,s in ca if s[baseline]<d['score'][baseline]}
            below_b={im for im,s in ca if s[candidate]<d['score'][candidate]}
            tie_a={im for im,s in ca if s[baseline]==d['score'][baseline]}
            tie_b={im for im,s in ca if s[candidate]==d['score'][candidate]}
            require((len(below_a)>=49)==bool(a) and (len(below_b)>=49)==bool(b),'Strict calibration rank identity')
            state=lambda pred:('TP' if pred else 'FN') if d['label'] else ('FP' if pred else 'TN')
            expected=dict(label=d['label'],has_small=int(bool(d['small'])),baseline_score=d['score'][baseline],candidate_score=d['score'][candidate],
                baseline_threshold=thresholds[k[0],k[1]][baseline],candidate_threshold=thresholds[k[0],k[1]][candidate],
                baseline_rank=len(below_a),candidate_rank=len(below_b),baseline_prediction=a,candidate_prediction=b,
                transition=state(a)+'_to_'+state(b),baseline_calibration_ties=len(tie_a),candidate_calibration_ties=len(tie_b),
                pair_orders_gained=len(below_b-below_a),pair_orders_lost=len(below_a-below_b))
            fields(paired[pair],expected,'paired/'+str(pair))
            for name,ids in [('baseline_tied_ids',tie_a),('candidate_tied_ids',tie_b),
                             ('entered_calibration_ids',below_b-below_a),('left_calibration_ids',below_a-below_b)]:
                actual=json.loads(paired[pair][name]);want=ids if a!=b else set()
                require(len(actual)==len(set(actual)) and set(actual)==want,'Calibration witness mismatch')
            if candidate=='HF_top' and d['label'] and d['small'] and a and not b:new_small_fn.append(k)
            for component in d['small']:
                ha,hb=component['hits'][MAP[baseline]],component['hits'][MAP[candidate]]
                ga,gb=bool(a and ha),bool(b and hb)
                if ga!=gb:
                    expected_changes[pair+(component['component_id'],)]=dict(area=component['area'],
                        change='lost' if ga else 'recovered',baseline_hit_pixels=ha,candidate_hit_pixels=hb)
            if d['label']:
                expected_order_keys.add(pair);require(pair in ordering,'Missing anomaly ordering')
                normal_keys=[n for n in groups[k[:3]] if not tests[n]['label']]
                transitions=Counter((order_state(d['score'][baseline],tests[n]['score'][baseline]),
                                     order_state(d['score'][candidate],tests[n]['score'][candidate])) for n in normal_keys)
                value={'lose':0.,'tie':.5,'win':1.}
                expected_order=dict(normal_count=len(normal_keys),
                    improved_pairs=sum(n for (x,z),n in transitions.items() if value[z]>value[x]),
                    worsened_pairs=sum(n for (x,z),n in transitions.items() if value[z]<value[x]),
                    baseline_concordance=math.fsum(value[x]*n for (x,z),n in transitions.items()),
                    candidate_concordance=math.fsum(value[z]*n for (x,z),n in transitions.items()),
                    **{x+'_to_'+z:transitions[x,z] for x in value for z in value})
                fields(ordering[pair],expected_order,'ordering/'+str(pair))
    require(set(paired)==expected_pair_keys and set(ordering)==expected_order_keys,'Paired/order coverage')
    saved_changes=indexed(rows(results/'small_component_changes.csv.gz'),lambda r:pair_key(r)+(int(r['component_id']),))
    require(set(saved_changes)==set(expected_changes),'Small component gross-change identities differ')
    for k,v in expected_changes.items():fields(saved_changes[k],v,'component change/'+str(k))
    losses=[k for k,v in expected_changes.items() if k[5]=='HF_top' and v['change']=='lost']
    gates=dict(total_FP_reduced=expected_summaries['all4','HF_top']['FP']<expected_summaries['all4','HiFusion']['FP'],
        each_condition_FPR_protected=all(expected_summaries[c,'HF_top']['fpr']<=expected_summaries[c,'HiFusion']['fpr']+1e-12 for c in protocol['scope']['conditions']),
        each_condition_recall_protected=all(expected_summaries[c,'HF_top']['recall']>=expected_summaries[c,'HiFusion']['recall']-1e-12 for c in protocol['scope']['conditions']),
        no_new_small_image_FN=not new_small_fn,no_original_gated_small_hits_lost=not losses)
    require(receipt['gates']==gates,'Screen gates differ')
    require(receipt['screen']==('PASS_DESCRIPTIVE_SCREEN' if all(gates.values()) else 'NO_GO'),'Screen status differs')
    near(receipt['new_small_image_miss_decisions'],len(new_small_fn),'Small image losses')
    near(receipt['new_small_image_miss_unique_images'],len({k[3] for k in new_small_fn}),'Unique small image losses')
    near(receipt['lost_gated_small_component_decisions'],len(losses),'Small component losses')
    intervals=rows(results/'paired_intervals.csv')
    require(len(intervals)==20,'Bootstrap output coverage')
    require(protocol['bootstrap']['draws']==2000 and protocol['bootstrap']['seed']==20261023,'Bootstrap setting changed')
    for row in intervals:
        require(-1 <= float(row['lower']) <= float(row['upper']) <= 1,'Invalid bootstrap interval')
    report=dict(status='PASS_INDEPENDENT_SAVED_RANK_ERROR_AUDIT',protocol_sha256=protocol_hash,
        auditor_sha256=digest(__file__),producer_receipt_sha256=digest(results/'receipt.json'),
        extractor_receipt_sha256=digest(extracted/'receipt.json'),bound_source_files=bindings_checked,
        readout_rows=len(readouts),test_images=len(tests),raw_HF_top_decisions_verified=raw_candidate_decisions,
        cells_verified=len(saved_cells),old_image_cells_verified=len(old_images),old_small_component_cells_verified=len(old_pixels),
        summary_rows_verified=len(summaries),paired_image_rows_verified=len(paired),ordering_rows_verified=len(ordering),
        gross_component_change_rows_verified=len(saved_changes),screen=receipt['screen'],gates=gates,
        new_small_image_miss_decisions=len(new_small_fn),new_small_image_miss_unique_images=len({k[3] for k in new_small_fn}),
        lost_gated_small_component_decisions=len(losses),elapsed_seconds=time.perf_counter()-start,
        scope='stdlib independent recomputation from frozen scores and extracted scalar/component payloads; no production code imported',
        limitations=['Raw feature neighborhoods, pixel maps and GT labeling not recomputed by this auditor.',
                    'Bootstrap settings/ranges checked; bootstrap samples and quantiles not independently regenerated.',
                    'Previously exposed development cohort; no statistical noninferiority or generalization claim.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:report[k] for k in ('status','cells_verified','paired_image_rows_verified','ordering_rows_verified','screen')}))


def self_test():
    for values in [list(range(50)),[0.]*50,[0.]*48+[2.,2.]]:
        for query in [-1.,0.,2.,48.,49.,50.]:
            require((sum(x<query for x in values)>=49)==(query>sorted(values)[48]),'rank/ties fixture')
    require(rank_metrics([(0,1),(1,1)])==(.5,.5),'Tied ranking fixture')
    auc,ap=rank_metrics([(1,2),(0,2),(1,1),(0,0)])
    near(auc,.625,'Hand AUROC');near(ap,7/12,'Hand AP')
    baseline=[1,0,0];candidate=[0,1,1];hits=[3,2,4]
    lost=[i for i in range(3) if baseline[i]*hits[i]>0 and candidate[i]*hits[i]==0]
    recovered=[i for i in range(3) if baseline[i]*hits[i]==0 and candidate[i]*hits[i]>0]
    require(lost==[0] and recovered==[1,2],'Gross loss cannot cancel with recoveries')
    require(order_state(2,2)=='tie' and order_state(2,1)=='win' and order_state(1,2)=='lose','Ordering states')
    try:near(1,2,'deliberate corruption')
    except ValueError:pass
    else:raise ValueError('Corruption not detected')
    print('PASS: rank/ties, hand AUROC/AP, gross gated loss, ordering, corruption detection')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','extracted','results','output'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:
        require(all(getattr(args,n) for n in ('root','extracted','results','output')),'All input paths required')
        audit(args.root,args.extracted,args.results,args.output)
