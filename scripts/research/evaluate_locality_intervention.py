"""Evaluate saved vectors only, using the preregistered execution protocol.

No model import, fitting, thresholds or image/GT reads. Requires numpy.
The three arms share the same source-image unit for paired summaries.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ('original','late2','isolated')
CONTEXTS = ('original','swap_r4','dim_r4','swap_r8','dim_r8')
EDITS = ('none','stripe','checker')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit(x):
    x = np.asarray(x,dtype=np.float64)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def cosine(a,b):
    # 1/2 squared chordal distance is numerically stable for near-equal vectors.
    return .5*np.sum((unit(a)-unit(b))**2,axis=-1)


def erank(v):
    v = unit(v); v = v-v.mean(axis=0,keepdims=True)
    singular = np.linalg.svd(v,compute_uv=False)
    p = singular**2/np.sum(singular**2)
    p = p[p > 0]
    return float(np.exp(-np.sum(p*np.log(p))))


def evaluate(results, inputs_path, protocol_path, output):
    assert not output.exists(), 'Refuse to overwrite results'
    p = json.loads(protocol_path.read_text())
    receipt = json.loads((results/'receipt.json').read_text())
    assert receipt['status'] == 'FORWARDS_COMPLETE_EVALUATION_PENDING'
    assert receipt['image_forwards'] == 392 and receipt['training_updates'] == 0
    assert receipt['protocol_sha256'] == sha(protocol_path)
    assert receipt['script_sha256'] == p['runner_sha256']
    assert receipt['input_receipt_sha256'] == sha(inputs_path) == p['input_receipt_sha256']
    inputs = json.loads(inputs_path.read_text())['variants']
    keys = {(r['source_index'],r['context'],r['local_edit']):i for i,r in enumerate(inputs)}
    assert len(keys) == 128 and len(receipt['files']) == 392
    vectors = {}
    for arm in ARMS:
        for i in range(128):
            name = f'{arm}/{i:03d}.npz'
            assert sha(results/name) == receipt['files'][name]['sha256']
            with np.load(results/name,allow_pickle=False) as z:
                vectors[arm,i] = {k:z[k].astype(np.float64) for k in ('center_norm','center_raw','island_norm')}
            v = vectors[arm,i]
            assert v['center_norm'].shape == v['center_raw'].shape == (4,384)
            assert v['island_norm'].shape == (81,384)
            assert all(np.isfinite(a).all() for a in v.values())
    for name,data in receipt['files'].items():
        assert sha(results/name) == data['sha256']

    integrity = {'saved_files_sha256_checked':392,'identity_max_abs':0.,'identity_max_unit_l2':0.,
                 'all_layer_isolation_max_abs':0.,'all_layer_isolation_max_unit_l2':0.,
                 'late2_preintervention_depths_max_abs':0.,'patch_embedding_hash_matches':0,
                 'parity_max_abs':max(r['all_tokens_all_depths_max_abs'] for r in receipt['parity']),
                 'parity_max_unit_l2':max(r['all_tokens_all_depths_max_unit_l2'] for r in receipt['parity'])}
    for arm in ARMS:
        for (s,c,e),i in keys.items():
            j = keys[(s,'original',e)]
            hv = receipt['files'][f'{arm}/{i:03d}.npz']['patch_island_sha256']
            hj = receipt['files'][f'original/{j:03d}.npz']['patch_island_sha256']
            assert hv == hj
            integrity['patch_embedding_hash_matches'] += 1
            v,b = vectors[arm,i],vectors[arm,j]
            if c == 'sham' or arm == 'isolated':
                prefix = 'identity' if c == 'sham' else 'all_layer_isolation'
                for name in ('center_norm','center_raw','island_norm'):
                    integrity[prefix+'_max_abs'] = max(integrity[prefix+'_max_abs'],float(np.abs(v[name]-b[name]).max()))
                    integrity[prefix+'_max_unit_l2'] = max(integrity[prefix+'_max_unit_l2'],float(np.linalg.norm(unit(v[name])-unit(b[name]),axis=-1).max()))
            if arm == 'late2':
                for name in ('center_norm','center_raw'):
                    difference = np.abs(v[name][:3]-vectors['original',i][name][:3]).max()
                    integrity['late2_preintervention_depths_max_abs'] = max(integrity['late2_preintervention_depths_max_abs'],float(difference))
    tol = p['tolerances']
    integrity['pass'] = all(integrity[k] <= (tol['feature_unit_l2'] if k.endswith('unit_l2') else tol['feature_max_abs'])
                            for k in integrity if 'max_' in k)

    # D: source x remote context x local edit x depth; L: source x context x edit x depth.
    drift, local, interaction = {}, {}, {}
    for arm in ARMS:
        drift[arm] = np.empty((8,4,3,4))
        local[arm] = np.empty((8,5,2,4))
        interaction[arm] = np.empty((8,4,2,4))
        for s in range(1,9):
            def v(c,e):
                return vectors[arm,keys[(s,c,e)]]['center_norm']
            for ci,c in enumerate(CONTEXTS[1:]):
                for ei,e in enumerate(EDITS):
                    drift[arm][s-1,ci,ei] = cosine(v(c,e),v('original',e))
                for ei,e in enumerate(EDITS[1:]):
                    interaction[arm][s-1,ci,ei] = np.linalg.norm(
                        (unit(v(c,e))-unit(v(c,'none')))-(unit(v('original',e))-unit(v('original','none'))),axis=-1)
            for ci,c in enumerate(CONTEXTS):
                for ei,e in enumerate(EDITS[1:]):
                    local[arm][s-1,ci,ei] = cosine(v(c,e),v(c,'none'))

    # Exactly the groups and denominators specified before seeing outputs.
    gate = p['candidate_qualification'];floor = tol['identifiable_cosine_floor']
    rng = np.random.default_rng(p['statistics']['seed'])
    boot = rng.integers(0,8,size=(p['statistics']['bootstrap_draws'],8))
    remote_rows,local_rows = [],[]
    for ci,c in enumerate(CONTEXTS[1:]):
        a,b = drift['original'][:,ci,0,-1],drift['late2'][:,ci,0,-1]
        den = float(np.median(a));identifiable = den > floor
        ratio = float(np.median(b)/den) if identifiable else None
        bootstrap_den = np.median(a[boot],axis=1)
        bootstrap_ratio = np.median(b[boot],axis=1)/np.maximum(bootstrap_den,np.finfo(float).tiny)
        remote_rows.append({'context':c,'original_median':den,'late2_median':float(np.median(b)),
                            'isolated_median':float(np.median(drift['isolated'][:,ci,0,-1])),
                            'late2_over_original':ratio,'source_bootstrap_ratio_95':np.quantile(bootstrap_ratio,[.025,.975]).tolist(),
                            'bootstrap_denominator_below_floor_count':int((bootstrap_den<=floor).sum()),
                            'identifiable':identifiable,'pass':bool(identifiable and ratio <= gate['remote_ratio_max_each_context']),
                            'late2_lower_source_count':int((b<a).sum()),'source_count':8})
    for ci,c in enumerate(CONTEXTS):
        for ei,e in enumerate(EDITS[1:]):
            a,b = local['original'][:,ci,ei,-1],local['late2'][:,ci,ei,-1]
            valid = a > floor;identifiable = bool(valid.all())
            ratios = b/a
            median,minimum = (float(np.median(ratios)),float(ratios.min())) if identifiable else (None,None)
            local_rows.append({'context':c,'edit':e,'original_median':float(np.median(a)),
                               'late2_median':float(np.median(b)),'median_paired_retention':median,
                               'minimum_source_retention':minimum,'identifiable':identifiable,
                               'unidentifiable_source_ids':[i+1 for i in range(8) if not valid[i]],
                               'source_bootstrap_median_retention_95':np.quantile(np.median(ratios[boot],axis=1),[.025,.975]).tolist() if identifiable else None,
                               'pass':bool(identifiable and median>=gate['local_median_ratio_min_each_group'] and
                                           minimum>=gate['local_min_source_ratio_min_each_group'])})
    dispersion = {}
    tri = np.triu_indices(8,k=1)
    for arm in ARMS:
        values = np.stack([vectors[arm,keys[(s,'original','none')]]['center_norm'][-1] for s in range(1,9)])
        distances = cosine(values[:,None,:],values[None,:,:])[tri]
        dispersion[arm] = {'mean_pairwise_cosine':float(distances.mean()),'effective_rank':erank(values),
                           'pairwise_cosine':distances.tolist(),'pair_count':28,'source_count':8}
    distance_ratio = dispersion['late2']['mean_pairwise_cosine']/dispersion['original']['mean_pairwise_cosine']
    rank_ratio = dispersion['late2']['effective_rank']/dispersion['original']['effective_rank']
    dispersion_gate = {'mean_distance_ratio':distance_ratio,'effective_rank_ratio':rank_ratio,
                       'pass':bool(distance_ratio>=gate['between_source_mean_cosine_ratio_min'] and
                                   rank_ratio>=gate['between_source_effective_rank_ratio_min'])}
    if not integrity['pass']:decision = 'IMPLEMENTATION_CHECK_FAILED'
    elif not all(r['identifiable'] for r in remote_rows+local_rows):decision = gate['inconclusive_label']
    elif all(r['pass'] for r in remote_rows+local_rows) and dispersion_gate['pass']:decision = gate['pass_label']
    else:decision = gate['fail_label']
    evaluation = {'status':decision,'classification':'OUR_EXPERIMENT_NORMAL_SYNTHETIC_PROBE_ONLY',
                  'receipt_sha256':sha(results/'receipt.json'),'protocol_sha256':sha(protocol_path),
                  'evaluation_script_sha256':sha(__file__),'engineering_checks':integrity,
                  'remote_context_groups':remote_rows,'local_response_groups':local_rows,
                  'source_dispersion':dispersion,'source_dispersion_gate':dispersion_gate,
                  'passed_group_counts':{'remote_context':sum(r['pass'] for r in remote_rows),'remote_total':4,
                                         'local_response':sum(r['pass'] for r in local_rows),'local_total':10},
                  'cost':{k:receipt[k] for k in ['image_forwards','wall_seconds','sum_forward_seconds',
                                               'peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','training_updates']},
                  'limits':['8 candle normal-fit sources; development and not independent confirmation',
                            'local edits are synthetic sensitivity probes, not real defects',
                            'context swaps can create seams/OOD; dim and guard controls do not prove natural-shift robustness',
                            'all-layer invariance is a construction control, not a selectable algorithm',
                            '392 forwards were run once; analysis adds zero encoder/GPU calls',
                            'shared-GPU timing, no detector metrics or threshold changes'],
                  'source_ids':{s:inputs[keys[(s,'original','none')]]['source_image_id'] for s in range(1,9)},
                  'per_source_arrays':{'axis_drift':['source','remote_context','local_edit','depth'],
                                       'axis_local':['source','context','local_edit_without_none','depth'],
                                       'depths':[3,6,9,12],'drift':{k:v.tolist() for k,v in drift.items()},
                                       'local':{k:v.tolist() for k,v in local.items()},
                                       'interaction_unit_l2':{k:v.tolist() for k,v in interaction.items()}}}
    output.mkdir(parents=True)
    (output/'evaluation.json').write_text(json.dumps(evaluation,indent=2,allow_nan=False)+'\n')
    for name,rows in [('remote_context',remote_rows),('local_response',local_rows)]:
        with (output/(name+'.csv')).open('w') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:evaluation[k] for k in ['status','engineering_checks','remote_context_groups',
                                               'local_response_groups','source_dispersion_gate','cost']}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a = ap.parse_args();evaluate(a.results,a.inputs,a.protocol,a.output)
