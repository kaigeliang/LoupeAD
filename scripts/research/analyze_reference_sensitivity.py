"""Frozen CPU diagnostic of reference sensitivity; no fitting or score fusion.

Queries are the previously selected peaks, not GT-selected new features.
Reference-variation statistics are joined to existing labels/predictions only
after the GT-free matcher finishes. All results remain development diagnostics.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import collections
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ARMS=('RAW_HF','SCALAR','DIRECTION','ABS_DIRECTION','INSTANCE','RANDOM_SIGN')
FEATURES=('distance_original','distance_mean','distance_range','distance_relative_range',
          'direction_angle_mean_deg','direction_angle_max_deg','normal_displacement_mean')
SCORES={'distance_original':1,'HF':1,'distance_relative_range':-1,'direction_angle_mean_deg':-1}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:
        return json.load(f)


def save(p,v):
    Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def table(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)


def key(r):
    return r['class_name'],int(r['seed']),r['condition'],r['image']


def rank(x):
    order=np.argsort(x,kind='stable');result=np.empty(len(x),float)
    start=0
    while start<len(x):
        stop=start+1
        while stop<len(x) and x[order[stop]]==x[order[start]]:stop+=1
        result[order[start:stop]]=(start+stop-1)/2
        start=stop
    return result


def auc(p,n):
    a=np.concatenate([p,n]);r=rank(a)+1
    result=(r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n))
    direct=np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:]))
    assert abs(result-direct)<1e-12
    return float(result)


def corr(x,y):
    if len(x)<8 or np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(rank(x),rank(y))[0,1])


def run(repo,protocol,matched,old_matched,out):
    assert not out.exists()
    start=time.monotonic();p=read(protocol)
    assert sha(__file__)==p['analysis_source_sha256']
    for path,h in p['analysis_inputs'].items():assert sha(repo/path)==h
    receipt=read(matched/'receipt.json')
    assert receipt['protocol_sha256']==sha(protocol)
    assert receipt['status']=='COMPLETE_FIXED_QUERY_REFERENCE_MATCH_CPU'
    for name,h in receipt['artifacts'].items():assert sha(matched/name)==h
    assert sha(old_matched/'vectors.npz')==p['old_vectors_sha256']
    root=repo/'research/outputs'
    repaired=root/'latent_information_probe_repaired_v1'
    rows=read(root/'cached_information_probe_v1/rows.json')
    loc={key(r):r for r in read(root/'defect_evidence_location_v1/corrected/rows.json.gz')}
    request=read(repaired/'request.json.gz')['queries'];mapping={key(r):i for i,r in enumerate(request)}
    assert len(rows)==len(loc)==len(mapping)==11520
    ix=np.array([mapping[key(r)] for r in rows])
    v=dict(np.load(matched/'matches.npz',allow_pickle=False))
    old=dict(np.load(old_matched/'vectors.npz',allow_pickle=False))
    own=np.array([p['target_reference_seeds'].index(r['seed']) for r in rows])
    d=v['distance'][ix];angle=np.degrees(np.arccos(v['residual_cosine'][ix]))
    assert v['nonzero'].all(), 'Undefined unit direction; do not silently analyze zero residuals'
    assert np.array_equal(d[np.arange(len(rows)),own],old['distance'][ix])
    assert np.array_equal(v['bank_index'][ix][np.arange(len(rows)),own],old['bank_index'][ix])
    scores=dict(np.load(repaired/'run/scores.npz',allow_pickle=False))
    for r in rows:assert loc[key(r)]['global_peak_xy']==request[mapping[key(r)]]['peak_xy']
    y=np.array([r['label'] for r in rows]);hf=np.array([r['HF_alarm'] for r in rows])
    small=np.array([r['has_small'] for r in rows]);inside=np.array([loc[key(r)]['peak_in_small'] for r in rows])
    outside=np.array([loc[key(r)]['peak_in_background'] for r in rows])
    images=np.array([r['image'] for r in rows]);cls=np.array([r['class_name'] for r in rows]);fold=np.array([r['fold'] for r in rows])
    features=dict(distance_original=d[np.arange(len(rows)),own],distance_mean=d.mean(1),
        distance_range=np.ptp(d,axis=1),distance_relative_range=np.ptp(d,axis=1)/np.maximum(d.mean(1),1e-12),
        direction_angle_mean_deg=angle.mean(1),direction_angle_max_deg=angle.max(1),
        normal_displacement_mean=v['normal_displacement'][ix].mean(1),HF=scores['GROUP5'][:,0])
    cohorts={'normal_FP':(y==0)&hf,'normal_TN':(y==0)&~hf,
        'small_peak_all':inside,'small_peak_TP':inside&hf,'small_peak_FN':inside&~hf,
        'anomaly_peak_outside':(y==1)&outside,'all_has_small':small}
    cells=collections.defaultdict(list)
    for i,r in enumerate(rows):cells[key(r)[:3]].append(i)
    # Label-free geometry statistics are related to frozen rank loss, not to
    # counterfactual classifier predictions (trained coefficients are unavailable).
    rank_loss=np.full(len(rows),np.nan);relative_rank_loss=np.full(len(rows),np.nan)
    oracle=np.zeros((len(rows),6),bool)
    for cell,ii in cells.items():
        ii=np.array(ii);nn=ii[y[ii]==0]
        for ai in range(6):
            t=np.sort(scores['LOCO'][nn,ai])[(95*len(nn)+99)//100-1]
            oracle[ii,ai]=scores['LOCO'][ii,ai]>t
        for f in range(5):
            pp=ii[(y[ii]==1)&(fold[ii]==f)];neg=nn[fold[nn]==f]
            def wins(regime,ai):
                a=scores[regime][pp,ai,None];b=scores[regime][neg,ai][None,:]
                return ((a>b)+.5*(a==b)).mean(1)
            rank_loss[pp]=wins('GROUP5',2)-wins('LOCO',2)
            relative_rank_loss[pp]=rank_loss[pp]-(wins('GROUP5',1)-wins('LOCO',1))
    cohorts['small_peak_direction_new_FN']=inside&oracle[:,0]&~oracle[:,2]
    cohorts['small_peak_direction_retained_TP']=inside&oracle[:,0]&oracle[:,2]
    out.mkdir();stats=[];aucrows=[];pairrows=[];correlations=[];rowout=[]
    for c in ['all']+sorted(set(cls)):
        for name,sel in cohorts.items():
            mask=sel&((cls==c) if c!='all' else True)
            for feature,x in features.items():
                z=x[mask]
                stats.append(dict(class_name=c,cohort=name,feature=feature,observations=len(z),
                    unique_originals=len(set(images[mask])),mean=float(z.mean()) if len(z) else None,
                    q25=float(np.quantile(z,.25)) if len(z) else None,
                    median=float(np.median(z)) if len(z) else None,q75=float(np.quantile(z,.75)) if len(z) else None))
    for cell,ids in sorted(cells.items()):
        ii=np.array(ids);meta=dict(class_name=cell[0],seed=cell[1],condition=cell[2])
        nn=ii[cohorts['normal_FP'][ii]]
        for name in ('small_peak_TP','small_peak_all','small_peak_FN'):
            pp=ii[cohorts[name][ii]]
            for feature,sign in SCORES.items():
                val=auc(sign*features[feature][pp],sign*features[feature][nn]) if len(pp)*len(nn) else None
                aucrows.append(dict(**meta,cohort=name,feature=feature,direction=sign,
                                    positives=len(pp),normal_FP=len(nn),AUC=val))
        # Prespecified no-replacement greedy pairs, same class/source seed/condition.
        # Tie order is deterministic original-ID order. Caliper is symmetric relative
        # difference <= 0.10; no thresholds are optimized from labels or outcomes.
        pp=ii[cohorts['small_peak_TP'][ii]]
        for mode in ('distance_only','distance_and_HF'):
            candidates=[]
            for a in pp:
                for b in nn:
                    rd=abs(features['distance_original'][a]-features['distance_original'][b])/max((features['distance_original'][a]+features['distance_original'][b])/2,1e-12)
                    rh=abs(features['HF'][a]-features['HF'][b])/max((features['HF'][a]+features['HF'][b])/2,1e-12)
                    if rd<=.1 and (mode=='distance_only' or rh<=.1):
                        candidates.append((rd if mode=='distance_only' else max(rd,rh),str(images[a]),str(images[b]),int(a),int(b),float(rd),float(rh)))
            usedp,usedn=set(),set()
            for _,_,_,a,b,rd,rh in sorted(candidates):
                if a in usedp or b in usedn:continue
                usedp.add(a);usedn.add(b)
                pairrows.append(dict(**meta,mode=mode,positive_row=a,normal_row=b,
                    positive_image=images[a],normal_image=images[b],distance_relative_gap=rd,HF_relative_gap=rh,
                    positive_distance=float(features['distance_original'][a]),normal_distance=float(features['distance_original'][b]),
                    positive_HF=float(features['HF'][a]),normal_HF=float(features['HF'][b]),
                    **{feature+'_difference':float(features[feature][a]-features[feature][b])
                       for feature in ('distance_relative_range','direction_angle_mean_deg')}))
        for name in ('small_peak_all','all_has_small'):
            pp=ii[cohorts[name][ii]]
            for feature in ('distance_original','distance_relative_range','direction_angle_mean_deg'):
                for lossname,loss in [('direction_loss',rank_loss),('direction_minus_scalar_loss',relative_rank_loss)]:
                    val=corr(features[feature][pp],loss[pp])
                    correlations.append(dict(**meta,cohort=name,feature=feature,loss=lossname,
                                             observations=len(pp),spearman=val))
    for i,r in enumerate(rows):
        rowout.append(dict(**r,peak_location='small_GT' if inside[i] else 'outside_GT' if outside[i] else 'large_GT',
            **{k:float(v[i]) for k,v in features.items()},
            direction_rank_loss=float(rank_loss[i]) if y[i] else None,
            direction_minus_scalar_rank_loss=float(relative_rank_loss[i]) if y[i] else None,
            direction_oracle_new_FN=bool(oracle[i,0] and not oracle[i,2] and small[i])))
    aggregates=[]
    for name in ('small_peak_TP','small_peak_all','small_peak_FN'):
        for feature in SCORES:
            for c in ['all']+sorted(set(cls)):
                rr=[r for r in aucrows if r['cohort']==name and r['feature']==feature and (c=='all' or r['class_name']==c)]
                valid=[r for r in rr if r['AUC'] is not None]
                percls=[np.mean([r['AUC'] for r in valid if r['class_name']==cc]) for cc in sorted({r['class_name'] for r in valid})]
                aggregates.append(dict(class_name=c,cohort=name,feature=feature,possible_cells=len(rr),
                    valid_cells=len(valid),represented_classes=len(percls),
                    macro_cell_AUC=float(np.mean([r['AUC'] for r in valid])) if valid else None,
                    macro_class_AUC=float(np.mean(percls)) if percls else None))
    pairsummary=[]
    for mode in ('distance_only','distance_and_HF'):
        for c in ['all']+sorted(set(cls)):
            rr=[r for r in pairrows if r['mode']==mode and (c=='all' or r['class_name']==c)]
            for feature in ('distance_relative_range','direction_angle_mean_deg'):
                diff=np.array([r[feature+'_difference'] for r in rr])
                pairsummary.append(dict(class_name=c,mode=mode,feature=feature,pairs=len(rr),
                    positive_originals=len({r['positive_image'] for r in rr}),normal_originals=len({r['normal_image'] for r in rr}),
                    cells=len({(r['class_name'],r['seed'],r['condition']) for r in rr}),
                    fraction_small_more_stable=float(np.mean((diff<0)+.5*(diff==0))) if len(rr) else None,
                    mean_difference=float(diff.mean()) if len(rr) else None,
                    median_difference=float(np.median(diff)) if len(rr) else None))
    for name,data in [('rows.csv',rowout),('cohort_statistics.csv',stats),('discrimination_cells.csv',aucrows),
                      ('discrimination_summary.csv',aggregates),('matched_pairs.csv',pairrows),
                      ('matched_summary.csv',pairsummary),('rank_loss_associations.csv',correlations)]:
        table(out/name,data)
    assert len(pairrows)>0
    assert not any(m in sys.modules for m in ('torch','sklearn','tensorflow'))
    assert all(sha(repo/path)==h for path,h in p['analysis_inputs'].items())
    save(out/'receipt.json',dict(status='COMPLETE_FIXED_QUERY_REFERENCE_SENSITIVITY_DIAGNOSIS',
        protocol_sha256=sha(protocol),source_sha256=sha(__file__),match_receipt_sha256=sha(matched/'receipt.json'),
        row_identities=11520,originals=len(set(images)),original_distance_and_index_parity=11520,
        input_hashes_unchanged=True,zero_residual_rows=0,wall_seconds=time.monotonic()-start,
        GPU_calls=0,encoder_calls=0,model_fits=0,prediction_calls=0,
        limits='Descriptive conditional on existing selected peaks, three reference seeds and old development data. Rank-loss association is not counterfactual classifier response or causal attribution. Caliper pairs are selected subsets and repeated originals; no new significance claims or deployment threshold.',
        artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(dict(status='COMPLETE',matched_pairs=len(pairrows),rows=len(rowout)),indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','protocol','matched','old-matched','output'):
        a.add_argument('--'+name,type=Path,required=True)
    args=a.parse_args();run(args.repo,args.protocol,args.matched,args.old_matched,args.output)
