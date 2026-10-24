#!/usr/bin/env python3
"""Independent new-method saved-normal audit and descriptive rank controls.

The threshold cohort describes ranking and which extreme normal is selected.
Its 1/50 rejection count is structural, never a measured generalization FPR.
Raw top-only and max-only use the same fixed threshold50 and strict rank49;
the existing max-of-two-fit-z score is reconstructed from the original fit50.
No normal role, readout, alpha, hyperparameter or method is selected here.
"""
import argparse
import csv
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

PLAN_SHA = '896f44bf8c890a462a4c21440b813b28a20e1d608ba0572b63ce7e4d891e30f5'
READOUTS = ('top', 'max', 'score')
BUDGETS = (32768, 65536, 131072)
SEEDS = (17, 29, 43)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with Path(path).open() as f:
        return json.load(f, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON ' + x)))


def quantile(values, p):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    i, j = math.floor(rank), math.ceil(rank)
    return ordered[i] + (ordered[j] - ordered[i]) * (rank - i)


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            out[k] = (i + j - 1) / 2
        i = j
    return out


def paired_stats(ids, a, b):
    n = len(ids)
    require(n == 50 and len(a) == len(b) == n, 'expected threshold50')
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    numerator = math.fsum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    denom = math.sqrt(math.fsum((x - ma)**2 for x in ra) * math.fsum((y - mb)**2 for y in rb))
    discordant = tie_mismatch = left_tied = right_tied = both_comparable = 0
    strongest = None
    for i, j in itertools.combinations(range(n), 2):
        da, db = a[i] - a[j], b[i] - b[j]
        discordant += da * db < 0
        tie_mismatch += (da == 0) != (db == 0)
        left_tied += da == 0
        right_tied += db == 0
        both_comparable += da != 0 and db != 0
        if da * db < 0 and (strongest is None or min(abs(da), abs(db)) > strongest['min_abs_gap']):
            strongest = {'image_a': ids[i], 'image_b': ids[j], 'left_values': [a[i], a[j]],
                         'right_values': [b[i], b[j]], 'min_abs_gap': min(abs(da), abs(db))}
    ta, tb = sorted(a)[48], sorted(b)[48]
    aa, ab = [x > ta for x in a], [x > tb for x in b]
    only_a = [i for i, x, y in zip(ids, aa, ab) if x and not y]
    only_b = [i for i, x, y in zip(ids, aa, ab) if y and not x]
    return {'n_images': n, 'spearman': numerator / denom if denom > 0 else None,
        'spearman_defined': denom > 0, 'left_unique_values': len(set(a)), 'right_unique_values': len(set(b)),
        'left_tied_pairs': left_tied, 'right_tied_pairs': right_tied, 'both_comparable_pairs': both_comparable,
        'discordant_fraction_among_comparable': discordant / both_comparable if both_comparable else None,
        'discordant_pairs': discordant, 'pair_denominator': n * (n - 1) // 2,
        'discordant_fraction': discordant / (n * (n - 1) // 2), 'tie_mismatch_pairs': tie_mismatch,
        'mean_absolute_rank_displacement': statistics.mean(abs(x-y) for x,y in zip(ra,rb)),
        'left_threshold_rank49': ta, 'right_threshold_rank49': tb,
        'left_rejections': sum(aa), 'right_rejections': sum(ab),
        'alarm_symmetric_difference': len(only_a) + len(only_b),
        'left_only_alarm_ids': only_a, 'right_only_alarm_ids': only_b,
        'strongest_discordant_pair_descriptive': strongest}


def arm(q, b, n):
    return f'Q{q}_B{b}_N{n}'


def comparison_specs():
    out = []
    for n in BUDGETS:
        for name, qa, ba, qb, bb in (
            ('query_given_BH', 'H', 'H', 'L', 'H'),
            ('query_given_BL', 'H', 'L', 'L', 'L'),
            ('bank_given_QH', 'H', 'H', 'H', 'L'),
            ('bank_given_QL', 'L', 'H', 'L', 'L'),
            ('diagonal_HH_LL', 'H', 'H', 'L', 'L')):
            out.append({'comparison': name, 'N': n, 'left_arm': arm(qa, ba, n), 'right_arm': arm(qb, bb, n)})
    for q in 'HL':
        for b in 'HL':
            out.append({'comparison': 'capacity_' + q + b, 'N': '131072_vs32768',
                        'left_arm': arm(q, b, 131072), 'right_arm': arm(q, b, 32768)})
    return out


def summarize(rows, fields):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[f] for f in fields), []).append(row)
    summaries = []
    for key, values in grouped.items():
        out = dict(zip(fields, key))
        out.update(groups=len(values), image_occurrences=sum(v['n_images'] for v in values),
                   all_groups_have_rank_inversion=all(v['discordant_pairs'] > 0 for v in values),
                   discordant_pairs_total=sum(v['discordant_pairs'] for v in values),
                   pair_denominator_total=sum(v['pair_denominator'] for v in values),
                   alarm_identity_changed_groups=sum(v['alarm_symmetric_difference'] > 0 for v in values),
                   alarm_symmetric_difference_total=sum(v['alarm_symmetric_difference'] for v in values))
        out['undefined_spearman_groups'] = sum(not v['spearman_defined'] for v in values)
        for f in ('left_tied_pairs','right_tied_pairs','tie_mismatch_pairs','both_comparable_pairs'):
            out[f+'_total'] = sum(v[f] for v in values)
        for f in ('spearman', 'discordant_fraction', 'discordant_fraction_among_comparable', 'mean_absolute_rank_displacement', 'left_unique_values', 'right_unique_values'):
            a = [v[f] for v in values if v[f] is not None]
            out[f] = {'defined_groups':len(a), 'undefined_groups':len(values)-len(a),
                      'mean': statistics.mean(a) if a else None, 'median': statistics.median(a) if a else None,
                      'min': min(a) if a else None, 'max': max(a) if a else None}
        summaries.append(out)
    return summaries


PROTOCOL_SHA = '720b1783c480e1aa2911638a6afa53fdf2896ec453e652c912d040f20af1b298'
METHODS = ('nn_cos_stitch','nn_l2_stitch','ldknn_l2_selected','ldknn_l2_parent',
           'nn_l2_tokenmax','patchcore_eq7_l2_tokenmax')
MATCHED = {'nn_cos_stitch':'original','nn_l2_stitch':'nn_cos_stitch',
           'ldknn_l2_selected':'nn_l2_stitch','ldknn_l2_parent':'nn_l2_stitch',
           'nn_l2_tokenmax':'nn_l2_stitch','patchcore_eq7_l2_tokenmax':'nn_l2_tokenmax'}
SOURCES = {'run_feature_method_controls.py','feature_control_methods.py',
           'run_crop_feature_controls.py','prepare_crop_feature_controls.py'}


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def close(a,b,label):
    require(number(a) and number(b) and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),label)


def json_lines(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite '+x)))


def verify_artifacts(directory,receipt,expected):
    require(set(receipt['artifacts'])==expected,'artifact name set mismatch')
    for name,digest in receipt['artifacts'].items():
        path=(directory/name).resolve()
        require(path.is_relative_to(directory.resolve()) and sha(path)==digest,'artifact content/path mismatch: '+name)


def id_sha(ids):
    width=4*max(map(len,ids))
    return hashlib.sha256(b''.join(i.encode('utf-32-le').ljust(width,b'\0') for i in ids)).hexdigest()


def verify_backend_gate(gate,receipt_gate,device):
    require(gate==receipt_gate,'backend gate receipt mismatch')
    require(gate['status']=='PASS_SYNTHETIC_BACKEND_GATE' and gate['target']==device,'backend gate scope/target')
    require(gate['tolerance_abs']==2e-5 and gate['k']==gate['b']==9,'backend gate parameters')
    require(gate['real_features_read'] is False and gate['self_exclusion_duplicate_ties_signed_scores']=='PASS','backend gate semantics')
    require(set(gate['errors'])=={'nn_0','nn_1','density','signed_ldknn','patchcore_score'},'backend gate error fields')
    require(all(number(x) and 0<=x<=2e-5 for x in gate['errors'].values()),'backend gate numerical failure')


def fixed_bindings(args):
    plan,protocol,execution=(load(x) for x in (args.plan,args.protocol,args.execution))
    old,new,audit=(load(x) for x in (args.original_run_dir/'receipt.json',args.run_dir/'receipt.json',args.original_audit))
    require(sha(args.plan)==PLAN_SHA and sha(args.protocol)==PROTOCOL_SHA,'frozen plan/protocol changed')
    require(execution['authorized'] is True and execution['version']==protocol['version']==new['version']=='same-feature-normal-method-controls-v1','execution/version mismatch')
    require(execution['methods']==list(METHODS)==new['methods'],'methods changed')
    require(execution['ldknn_k']==9 and execution['ldknn_alpha']==1 and execution['patchcore_b']==9,'method parameter changed')
    require(new['execution_sha256']==sha(args.execution),'execution hash mismatch')
    require(new['protocol_sha256']==execution['protocol']['sha256']==PROTOCOL_SHA,'protocol binding mismatch')
    require(new['plan_sha256']==old['plan_sha256']==execution['plan']['sha256']==PLAN_SHA,'plan binding mismatch')
    require(new['bundle_sha256']==old['bundle_sha256']==execution['bundle']['sha256'],'bundle binding mismatch')
    require(new['original_receipt_sha256']==execution['original_receipt']['sha256']==sha(args.original_run_dir/'receipt.json'),'original receipt binding')
    require(new['original_audit_sha256']==execution['original_audit']['sha256']==sha(args.original_audit),'original audit binding')
    require(audit['status']=='PASS_SAVED_NORMAL_RESULTS' and audit['plan_sha256']==PLAN_SHA and audit['bundle_sha256']==new['bundle_sha256'],'original audit scope')
    require(audit['bindings']['run']['receipt_sha256']==new['original_receipt_sha256'],'audit original run mismatch')
    require(old['status']=='NORMAL_MATRIX_COMPLETE' and new['status']=='NORMAL_METHOD_MATRIX_COMPLETE','matrix not complete')
    for r in (old,new):
        require(r['normal_only'] is True and r['test_images_read']==r['gt_masks_read']==0 and r['generalization_metrics_computed'] is False,'scope expanded')
    require(new['method_rows']==129600 and new['scalar_groups']==21600 and new['calibration_groups']==1296,'declared method counts')
    require(set(execution['source_sha256'])==SOURCES and new['source_sha256']==execution['source_sha256'],'source closure mismatch')
    for name,digest in execution['source_sha256'].items():
        require(sha(args.source_dir/name)==digest,'local frozen source differs: '+name)
    require(execution['source_sha256']['prepare_crop_feature_controls.py']==plan['preparation_script_sha256'],'preparation source binding')
    require(execution['source_sha256']['run_crop_feature_controls.py']==old['runner_sha256'],'base runner binding')
    require(execution['original_scalar_rows']['sha256']==old['artifacts']['scalar_rows.jsonl'],'original scalar binding')
    require(new['isolated_efficiency_benchmark'] is False,'shared benchmark scope')
    for field in ('max_wall_seconds','max_gpu_allocated_bytes','max_similarity_bytes'):
        require(0<execution[field]<=protocol['resources'][field],'resource ceiling changed: '+field)
    require(number(new['peak_gpu_allocated_bytes']) and 0<=new['peak_gpu_allocated_bytes']<=execution['max_gpu_allocated_bytes'],'reported GPU cap')
    backend=new['backend']
    require(backend['device']==execution['device']=='GPU-33996de9-eec4-e94b-5ce9-97e14150f401','backend device changed')
    require(backend['float']=='float32' and backend['tf32'] is False and backend['amp'] is False and backend['shared_gpu'] is True,'backend precision/shared scope')
    require(backend['query_chunk']==execution['query_chunk'] and backend['bank_chunk']==execution['bank_chunk'],'backend chunks changed')
    require(4*backend['query_chunk']*backend['bank_chunk']<=execution['max_similarity_bytes'],'workspace estimate exceeds cap')
    require(backend['cpu_threads']==2 and 0<backend['effective_allocator_fraction']<=execution['gpu_memory_fraction']<=.15,'backend resources')
    require(new['limitations']==execution['limitations'],'scope limitations changed')
    old_names={'scalar_rows.jsonl','calibration.json','normal_scores.json','paired_normal_effects.jsonl','normal_contrast_summary.json'}
    new_names={'method_scalar_rows.jsonl','method_calibration.json','method_normal_scores.json','density_statistics.json','original_scalar_parity.json','backend_gate.json'}
    new_names|={f'progress_{c}_{s}_{b}.json' for c in plan['groups'] for s in SEEDS for b in 'HL'}
    verify_artifacts(args.original_run_dir,old,old_names)
    verify_artifacts(args.run_dir,new,new_names)
    verify_backend_gate(load(args.run_dir/'backend_gate.json'),new['backend_gate'],execution['device'])
    return plan,protocol,execution,old,new


def index_scores(records,expected):
    result={}
    for row in records:
        key=(row['class_name'],row['reference_seed'],row['arm_id'],row['image_id'])
        require(key in expected and key not in result,'unexpected/duplicate score key')
        require(row['condition']=='clean' and row['role'] in ('normal_fit','normal_threshold'),'score scope')
        require(all(number(row[f]) for f in ('top','max','score','threshold')),'nonfinite score')
        require(row['top']<=row['max']+1e-10,'top exceeds maximum')
        require(type(row['alarm']) is bool,'alarm not boolean')
        result[key]=row
    require(set(result)==expected,'missing score rows')
    return result


def independent_calibration(scores,params,plan,methods):
    indexed={}
    for p in params:
        key=(p['class_name'],p['reference_seed'],p['arm_id'])
        require(key not in indexed,'duplicate calibration key');indexed[key]=p
    expected={(c,s,(m+'::' if m else '')+a['id']) for c in plan['groups'] for s in SEEDS for a in plan['arms'] for m in methods}
    require(set(indexed)==expected,'calibration key mismatch')
    boundary=[];null={'alarm_changes':0,'rank_changes':0,'comparisons':0}
    reject_counts={}
    for (c,s,a),p in indexed.items():
        fi,ti=plan['groups'][c]['normal_fit'],plan['groups'][c]['normal_threshold']
        fits={}
        for f in ('top','max'):
            v=[scores[c,s,a,i][f] for i in fi]
            med=quantile(v,.5);iqr=quantile(v,.75)-quantile(v,.25)
            require(iqr>1e-6*max(1.,max(map(abs,v))),'DEGENERATE_IQR')
            fits[f]=(med,iqr)
            close(p[f]['median'],med,'median mismatch');close(p[f]['iqr'],iqr,'IQR mismatch')
            raw=[scores[c,s,a,i][f] for i in ti];z=[(v-med)/iqr for v in raw]
            tr,tz=sorted(raw)[48],sorted(z)[48]
            null['comparisons']+=50
            null['alarm_changes']+=sum((v>tr)!=(w>tz) for v,w in zip(raw,z))
            null['rank_changes']+=sum(v!=w for v,w in zip(ranks(raw),ranks(z)))
        recalculated={i:max((scores[c,s,a,i][f]-fits[f][0])/fits[f][1] for f in ('top','max')) for i in fi+ti}
        threshold=sorted(recalculated[i] for i in ti)[48]
        close(p['threshold'],threshold,'rank49 mismatch')
        require(p['threshold_rank_1based']==49 and p['strict_greater'] is True and p['not_generalization_FPR'] is True,'calibration semantics')
        require(p['fit_ids_sha256']==id_sha(fi) and p['threshold_ids_sha256']==id_sha(ti),'calibration ID hashes')
        for i in fi+ti:
            row=scores[c,s,a,i]
            require(row['role']==('normal_fit' if i in fi else 'normal_threshold'),'score role mismatch')
            close(row['score'],recalculated[i],'recomputed score mismatch');close(row['threshold'],threshold,'row threshold mismatch')
            require(row['alarm']==(row['score']>row['threshold']),'saved strict alarm mismatch')
            if row['alarm']!=(recalculated[i]>threshold):
                boundary.append({'class_name':c,'seed':s,'arm_id':a,'image_id':i,'saved_margin':row['score']-row['threshold'],'independent_margin':recalculated[i]-threshold})
        count=sum(scores[c,s,a,i]['alarm'] for i in ti)
        require(count==p['in_sample_threshold_reject_count'] and 0<=count<=1,'calibration rejection count')
        reject_counts[str(count)]=reject_counts.get(str(count),0)+1
    require(null['alarm_changes']==null['rank_changes']==0,'positive affine null changed decisions/ranks')
    return {'groups':len(indexed),'score_rows':len(scores),'positive_affine_null':null,
            'threshold_rejection_counts_not_FPR':reject_counts,'strict_boundary_disagreements':boundary}


def validate_method_values(values,diagnostics,n):
    require(set(values)==set(METHODS),'method scalar keys')
    for m,v in values.items():
        require(set(v)=={'top','max'} and all(number(x) for x in v.values()),'method scalar shape/finite')
        require(v['top']<=v['max']+1e-10,'top scalar exceeds max')
        if not m.startswith('ldknn'):
            require(v['top']>=0 and v['max']>=0,'negative non-LD scalar')
    raw=values['nn_l2_tokenmax']['max'];pc=values['patchcore_eq7_l2_tokenmax']['max']
    for m in ('nn_l2_tokenmax','patchcore_eq7_l2_tokenmax'):
        require(values[m]['top']==values[m]['max'],'token scalar slots differ')
    require(0<=pc<=raw,'PC not within raw token max')
    require(number(diagnostics['pc_weight']) and 0<=diagnostics['pc_weight']<=1,'invalid PC weight')
    close(pc,raw*diagnostics['pc_weight'],'PC saved weight inconsistency')
    require(type(diagnostics['pc_query_index']) is int and 0<=diagnostics['pc_query_index']<4096,'PC query index')
    require(type(diagnostics['pc_reference_index']) is int and 0<=diagnostics['pc_reference_index']<131072,'PC parent ID range')
    for name in ('selected','parent'):
        require(number(diagnostics['ld_'+name+'_raw_max']),'invalid LD raw max')
        count=diagnostics['ld_'+name+'_negative_tokens']
        require(type(count) is int and 0<=count<=4096,'invalid negative token count')
    if n==131072:
        require(values['ldknn_l2_selected']==values['ldknn_l2_parent'],'full-N LD scalar null')
        require(diagnostics['ld_selected_raw_max']==diagnostics['ld_parent_raw_max'] and diagnostics['ld_selected_negative_tokens']==diagnostics['ld_parent_negative_tokens'],'full-N LD diagnostic null')


def matrices(args,plan,new_receipt):
    original_expected={(c,s,a['id'],i) for c,g in plan['groups'].items() for s in SEEDS for a in plan['arms'] for i in g['normal_fit']+g['normal_threshold']}
    expected={(c,s,m+'::'+a,i) for c,s,a,i in original_expected for m in METHODS}
    original=index_scores(load(args.original_run_dir/'normal_scores.json'),original_expected)
    scores=index_scores(load(args.run_dir/'method_normal_scores.json'),expected)
    raw_original={}
    for r in json_lines(args.original_run_dir/'scalar_rows.jsonl'):
        key=(r['class_name'],r['reference_seed'],r['arm_id'],r['image_id'])
        require(key in original_expected and key not in raw_original,'original raw key')
        require(all(original[key][f]==v for f,v in r.items()),'original raw/score mismatch');raw_original[key]=r
    require(set(raw_original)==original_expected,'original raw cohort')
    seen=set();parity={'rows':0,'top_abs':0.,'max_abs':0.};negative={'selected_tokens':0,'parent_tokens':0,'selected_rows':0,'parent_rows':0};full_null=0
    for row in json_lines(args.run_dir/'method_scalar_rows.jsonl'):
        key=(row['class_name'],row['reference_seed'],row['arm_id'],row['image_id'])
        require(key in original_expected and key not in seen,'new raw identity');seen.add(key)
        require(row['condition']=='clean' and row['role']==original[key]['role'],'new raw role/scope')
        n=int(row['arm_id'].rsplit('_N',1)[1]);values=row['methods'];diag=row['diagnostics']
        validate_method_values(values,diag,n)
        for method,v in values.items():
            target=scores[key[0],key[1],method+'::'+key[2],key[3]]
            for field in ('top','max'):require(target[field]==v[field],'raw method/final score mismatch')
        for f in ('top','max'):
            error=abs(values['nn_cos_stitch'][f]-raw_original[key][f]);require(error<=2e-5,'original NN cosine parity')
            parity[f+'_abs']=max(parity[f+'_abs'],error)
        parity['rows']+=1;full_null+=n==131072
        for name in ('selected','parent'):
            count=diag['ld_'+name+'_negative_tokens'];negative[name+'_tokens']+=count;negative[name+'_rows']+=count>0
        if n==131072:
            a=scores[key[0],key[1],'ldknn_l2_selected::'+key[2],key[3]]
            b=scores[key[0],key[1],'ldknn_l2_parent::'+key[2],key[3]]
            require(all(a[f]==b[f] for f in ('top','max','score','threshold','alarm')),'full-N calibrated LD null')
    require(seen==original_expected and full_null==7200,'new raw/full-N row counts')
    for observed in (load(args.run_dir/'original_scalar_parity.json'),new_receipt['original_scalar_parity']):
        require(observed['rows']==parity['rows']==21600,'parity count mismatch')
        for f in ('top_abs','max_abs'):close(observed[f],parity[f],'parity reported maximum mismatch')
    old_cal=independent_calibration(original,load(args.original_run_dir/'calibration.json'),plan,('',))
    new_cal=independent_calibration(scores,load(args.run_dir/'method_calibration.json'),plan,METHODS)
    return original,scores,{'original_calibration':old_cal,'method_calibration':new_cal,'cosine_parity':parity,'full_N_LD_equal_rows':full_null,'saved_negative_token_diagnostics':negative}


def compact_pair(ids,left,right):
    values=paired_stats(ids,left,right)
    return {k:v for k,v in values.items() if k not in ('left_threshold_rank49','right_threshold_rank49','left_only_alarm_ids','right_only_alarm_ids','strongest_discordant_pair_descriptive')}


def rank_analysis(plan,original,scores):
    def values(method,c,seed,arm_id,ids,field):
        source=original if method=='original' else scores
        arm_key=arm_id if method=='original' else method+'::'+arm_id
        return [source[c,seed,arm_key,i][field] for i in ids]
    all_methods=('original',)+METHODS
    comparisons=[];lookup={}
    for method in all_methods:
        for spec in comparison_specs():
            for field in READOUTS:
                for c,g in plan['groups'].items():
                    ids=g['normal_threshold']
                    for seed in SEEDS:
                        out={'method':method,**spec,'readout':field,'class_name':c,'reference_seed':seed,
                             **compact_pair(ids,values(method,c,seed,spec['left_arm'],ids,field),values(method,c,seed,spec['right_arm'],ids,field))}
                        lookup[method,spec['comparison'],str(spec['N']),field,c,seed]=out
                        if method!='original':comparisons.append(out)
    deltas=[]
    for row in comparisons:
        method=row['method'];baseline=MATCHED[method]
        ref=lookup[baseline,row['comparison'],str(row['N']),row['readout'],row['class_name'],row['reference_seed']]
        deltas.append({k:row[k] for k in ('method','comparison','N','readout','class_name','reference_seed')}|{
            'matched_baseline':baseline,'delta_discordant_fraction':row['discordant_fraction']-ref['discordant_fraction'],
            'delta_discordant_pairs':row['discordant_pairs']-ref['discordant_pairs'],
            'delta_spearman':row['spearman']-ref['spearman'] if row['spearman_defined'] and ref['spearman_defined'] else None,
            'method_spearman_defined':row['spearman_defined'],'baseline_spearman_defined':ref['spearman_defined'],
            'method_left_tied_pairs':row['left_tied_pairs'],'baseline_left_tied_pairs':ref['left_tied_pairs'],
            'method_right_tied_pairs':row['right_tied_pairs'],'baseline_right_tied_pairs':ref['right_tied_pairs'],
            'method_tie_mismatch_pairs':row['tie_mismatch_pairs'],'baseline_tie_mismatch_pairs':ref['tie_mismatch_pairs'],
            'method_both_comparable_pairs':row['both_comparable_pairs'],'baseline_both_comparable_pairs':ref['both_comparable_pairs'],
            'delta_both_comparable_pairs':row['both_comparable_pairs']-ref['both_comparable_pairs'],
            'delta_left_tied_pairs':row['left_tied_pairs']-ref['left_tied_pairs'],
            'delta_right_tied_pairs':row['right_tied_pairs']-ref['right_tied_pairs'],
            'delta_alarm_symmetric_difference':row['alarm_symmetric_difference']-ref['alarm_symmetric_difference'],
            'method_discordant_pairs':row['discordant_pairs'],'baseline_discordant_pairs':ref['discordant_pairs']})
    cross=[]
    for method in METHODS:
        for a in plan['arms']:
            for field in READOUTS:
                for c,g in plan['groups'].items():
                    ids=g['normal_threshold']
                    for seed in SEEDS:
                        cross.append({'method':method,'matched_baseline':MATCHED[method],'arm_id':a['id'],'readout':field,'class_name':c,'reference_seed':seed,
                            **compact_pair(ids,values(method,c,seed,a['id'],ids,field),values(MATCHED[method],c,seed,a['id'],ids,field))})
    require(len(comparisons)==6156 and len(deltas)==6156 and len(cross)==3888,'rank output count mismatch')
    grouped={}
    for row in deltas:grouped.setdefault(tuple(row[k] for k in ('method','matched_baseline','comparison','N','readout')),[]).append(row)
    delta_summaries=[]
    for key,rows in grouped.items():
        out=dict(zip(('method','matched_baseline','comparison','N','readout'),key));out['groups']=len(rows)
        out['groups_reduced_inversions']=sum(r['delta_discordant_pairs']<0 for r in rows)
        out['groups_increased_inversions']=sum(r['delta_discordant_pairs']>0 for r in rows)
        out['groups_zero_residual_inversions']=sum(r['method_discordant_pairs']==0 for r in rows)
        out['groups_reduced_inversions_with_fewer_comparable_pairs']=sum(r['delta_discordant_pairs']<0 and r['delta_both_comparable_pairs']<0 for r in rows)
        out['groups_zero_inversions_with_ties']=sum(r['method_discordant_pairs']==0 and (r['method_left_tied_pairs']>0 or r['method_right_tied_pairs']>0) for r in rows)
        out['method_undefined_spearman_groups']=sum(not r['method_spearman_defined'] for r in rows)
        out['baseline_undefined_spearman_groups']=sum(not r['baseline_spearman_defined'] for r in rows)
        for f in ('method_left_tied_pairs','baseline_left_tied_pairs','method_right_tied_pairs','baseline_right_tied_pairs',
                  'method_tie_mismatch_pairs','baseline_tie_mismatch_pairs','method_both_comparable_pairs','baseline_both_comparable_pairs'):
            out[f+'_total']=sum(r[f] for r in rows)
        for f in ('delta_discordant_fraction','delta_discordant_pairs','delta_spearman','delta_alarm_symmetric_difference',
                  'delta_both_comparable_pairs','delta_left_tied_pairs','delta_right_tied_pairs'):
            a=[r[f] for r in rows if r[f] is not None]
            out[f]={'defined_groups':len(a),'undefined_groups':len(rows)-len(a),
                    'mean':statistics.mean(a) if a else None,'min':min(a) if a else None,'max':max(a) if a else None}
        delta_summaries.append(out)
    summary={'arm_pair_comparisons':summarize(comparisons,('method','comparison','N','readout')),
             'same_arm_method_comparisons':summarize(cross,('method','matched_baseline','readout')),
             'residual_deltas':delta_summaries,'matched_baselines':MATCHED}
    return summary,{'arm_pair_details':comparisons,'same_arm_method_details':cross,'residual_delta_details':deltas}


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def self_test():
    ids=[str(i) for i in range(50)];x=list(range(50))
    assert compact_pair(ids,x,x)['spearman']==1
    r=compact_pair(ids,x,x[::-1]);assert r['spearman']==-1 and r['discordant_pairs']==1225 and r['alarm_symmetric_difference']==2
    r=compact_pair(ids,x,[3*i+7 for i in x]);assert r['discordant_pairs']==r['alarm_symmetric_difference']==0
    assert quantile(x,.25)==12.25 and quantile(x,.75)==36.75 and sorted(x)[48]==48
    vals={m:{'top':1.,'max':1.} for m in METHODS};vals['patchcore_eq7_l2_tokenmax']={'top':.5,'max':.5}
    vals['ldknn_l2_selected']={'top':-2.,'max':-1.};vals['ldknn_l2_parent']={'top':-2.,'max':-1.}
    diag={'pc_weight':.5,'pc_query_index':0,'pc_reference_index':0,'ld_selected_raw_max':-1.,'ld_parent_raw_max':-1.,'ld_selected_negative_tokens':4096,'ld_parent_negative_tokens':4096}
    validate_method_values(vals,diag,131072)
    for field,bad_value in [('pc_weight',1.1),('pc_query_index',4096),('ld_selected_negative_tokens',4097)]:
        bad=copy.deepcopy(diag);bad[field]=bad_value
        try:validate_method_values(vals,bad,131072)
        except ValueError:pass
        else:raise AssertionError('corrupt diagnostic accepted: '+field)
    bad=copy.deepcopy(vals);bad['ldknn_l2_parent']['max']=0.
    try:validate_method_values(bad,diag,131072)
    except ValueError:pass
    else:raise AssertionError('full-N mismatch accepted')
    bad=copy.deepcopy(vals);bad['patchcore_eq7_l2_tokenmax']={'top':2.,'max':2.}
    try:validate_method_values(bad,diag,32768)
    except ValueError:pass
    else:raise AssertionError('PC > raw accepted')
    assert len(comparison_specs())==19
    fi=['f'+str(i) for i in range(50)];ti=['t'+str(i) for i in range(50)]
    plan={'groups':{'fixture':{'normal_fit':fi,'normal_threshold':ti}},'arms':[{'id':'arm'}]}
    scores={};params=[];threshold=33.5/24.5
    for seed in SEEDS:
        for role,ids,offset in [('normal_fit',fi,0),('normal_threshold',ti,10)]:
            for i,image in enumerate(ids):
                score=(i+offset-24.5)/24.5
                scores['fixture',seed,'ld::arm',image]={'top':i+offset-100.,'max':i+offset-90.,
                    'score':score,'threshold':threshold,'alarm':score>threshold,'role':role}
        params.append({'class_name':'fixture','reference_seed':seed,'arm_id':'ld::arm',
            'top':{'median':-75.5,'iqr':24.5},'max':{'median':-65.5,'iqr':24.5},
            'threshold':threshold,'threshold_rank_1based':49,'strict_greater':True,'not_generalization_FPR':True,
            'fit_ids_sha256':id_sha(fi),'threshold_ids_sha256':id_sha(ti),'in_sample_threshold_reject_count':1})
    r=independent_calibration(scores,params,plan,('ld',));assert r['groups']==3 and not r['strict_boundary_disagreements']
    bad=copy.deepcopy(scores);bad['fixture',17,'ld::arm','t48']['alarm']=True
    try:independent_calibration(bad,params,plan,('ld',))
    except ValueError:pass
    else:raise AssertionError('nonstrict equality alarm accepted')
    bad=copy.deepcopy(params);bad[0]['top']['median']+=1
    try:independent_calibration(scores,bad,plan,('ld',))
    except ValueError:pass
    else:raise AssertionError('wrong fit accepted')
    try:independent_calibration(scores,params+[params[0]],plan,('ld',))
    except ValueError:pass
    else:raise AssertionError('duplicate calibration accepted')
    r=compact_pair(ids,[0.]*50,x)
    assert r['spearman'] is None and r['spearman_defined'] is False and r['left_tied_pairs']==1225
    assert r['right_tied_pairs']==r['both_comparable_pairs']==r['discordant_pairs']==0 and r['tie_mismatch_pairs']==1225
    a=summarize([dict(r,group='constant')],('group',))[0]
    assert a['undefined_spearman_groups']==1 and a['spearman']['mean'] is None and a['left_tied_pairs_total']==1225
    r=compact_pair(ids,[i//2 for i in x],x)
    assert r['left_tied_pairs']==25 and r['right_tied_pairs']==0 and r['both_comparable_pairs']==1200 and r['tie_mismatch_pairs']==25
    gate={'status':'PASS_SYNTHETIC_BACKEND_GATE','target':'device','tolerance_abs':2e-5,'k':9,'b':9,
          'self_exclusion_duplicate_ties_signed_scores':'PASS','real_features_read':False,
          'errors':dict.fromkeys(('nn_0','nn_1','density','signed_ldknn','patchcore_score'),0.)}
    verify_backend_gate(gate,copy.deepcopy(gate),'device')
    bad=copy.deepcopy(gate);bad['errors']['nn_0']=2.1e-5
    try:verify_backend_gate(bad,bad,'device')
    except ValueError:pass
    else:raise AssertionError('failing backend accepted')
    try:verify_backend_gate(gate,bad,'device')
    except ValueError:pass
    else:raise AssertionError('backend receipt mismatch accepted')
    return {'status':'SELF_TEST_PASS','checks':21,'scope':'Hand arithmetic, negative LD scalars, strict calibration and corrupted diagnostic/fit fixtures; no real method results.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir','original-run-dir','plan','protocol','execution','original-audit','source-dir','output'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:print(json.dumps(self_test()));return
    require(all(getattr(args,k.replace('-','_')) is not None for k in ('run-dir','original-run-dir','plan','protocol','execution','original-audit','source-dir','output')),'all paths required')
    paths={name:args.output.with_name(args.output.stem+'_'+name+'.csv') for name in ('arm_pair_details','same_arm_method_details','residual_delta_details')}
    require(not args.output.exists() and not any(p.exists() for p in paths.values()),'refuse output overwrite')
    result={'status':'FAIL','script_sha256':sha(__file__),'feature_verification':'NOT_RECOMPUTED_FEATURES'}
    try:
        plan,protocol,execution,old,new=fixed_bindings(args)
        original,scores,numeric=matrices(args,plan,new)
        summary,details=rank_analysis(plan,original,scores)
        for name,rows in details.items():write_csv(paths[name],rows)
        boundary=numeric['original_calibration']['strict_boundary_disagreements']+numeric['method_calibration']['strict_boundary_disagreements']
        result.update(status='PASS_SAVED_NORMAL_METHOD_RESULTS' if not boundary else 'NUMERICAL_BOUNDARY_REVIEW_REQUIRED',
            input_hashes={'plan':PLAN_SHA,'protocol':PROTOCOL_SHA,'execution':sha(args.execution),'original_receipt':sha(args.original_run_dir/'receipt.json'),'method_receipt':sha(args.run_dir/'receipt.json'),'original_audit':sha(args.original_audit)},
            source_sha256=execution['source_sha256'],numeric_audit=numeric,rank_controls=summary,
            csv_details={name:{'path':str(path),'sha256':sha(path),'rows':len(details[name])} for name,path in paths.items()},
            scope={'normal_development_only':True,'threshold_normals':300,'unique_images_not_900':True,
                   'no_parameter_selection':True,'in_sample_rejections_not_FPR':True,'raw_scores_in_report':False,
                   'paired_deltas':'method minus matched baseline; negative inversion delta means fewer strict inversions, which can arise from tie collapse rather than consistent ordering; not better anomaly detection.',
                   'source_chain':'Original bundle provenance inherited from the bound original independent audit; no feature arrays, neighborhoods, token distances or image maps recomputed.',
                   'not_verified':['nearest-ID correctness','density neighborhood correctness','PC Eq7 feature arithmetic','per-token full-N equality','stitch maps','recall','AUROC','generalization FPR','shift','novelty'],
                   'tie_limit':'Zero residual inversions or reduced inversion counts may arise solely from collapsed ties. Check tied/comparable pairs and undefined Spearman; no claim of improved ranking or detection.',
                   'rank_limit':'Strictly increasing scalar transformations cannot undo strict inversions. Nonlinear multi-readout or spatial methods are not ruled out. No superiority/equivalence p-value.'})
    except Exception as exc:result.update(error_type=type(exc).__name__,error=str(exc))
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'path':str(args.output),'sha256':sha(args.output)}))
    if result['status']!='PASS_SAVED_NORMAL_METHOD_RESULTS':raise SystemExit(2)


if __name__=='__main__':main()

