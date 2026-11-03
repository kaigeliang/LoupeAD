"""Frozen closed-peak rescue screen; predict is GT-free, evaluate is post-seal.

Original image alarms and dense pixel maps are retained. Rescue statistics do
not fit normal calibration images; each gets a strict maximum-cal20 threshold.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from scipy.ndimage import maximum_filter, white_tophat

ARMS=['official','c2pr','deep_closed','deep_max','raw_two_layer','shifted_closed','deep_tophat']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def csvsave(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def require(ok,msg):
    if not ok:raise ValueError(msg)

def closed(d):
    ring=np.ones((5,5),bool);ring[1:4,1:4]=False
    return np.maximum(d-maximum_filter(d,footprint=ring,mode='constant',cval=np.inf),0)

def statistics(grids,keep):
    require(grids.ndim==3 and grids.shape[0]==5 and np.isfinite(grids).all(),'map shape/finite')
    d=grids[0].astype(np.float64);m=2*grids[1].astype(np.float64)-d
    require(m.min()>=-1e-12 and m.max()<=2+1e-12,'recovered middle domain')
    m=np.maximum(m,0);keep=np.asarray(keep).reshape(d.shape).astype(bool)
    valid=keep.copy();valid[:2]=False;valid[-2:]=False;valid[:,:2]=False;valid[:,-2:]=False
    cd,cm=closed(d),closed(m)
    shifted=np.roll(cm,(d.shape[0]//2,d.shape[1]//2),(0,1))
    maps={'c2pr':np.sqrt(cd*cm),'deep_closed':cd,'deep_max':d,
          'raw_two_layer':np.sqrt(d*m),'shifted_closed':np.sqrt(cd*shifted),
          'deep_tophat':white_tophat(d,size=(5,5),mode='reflect')}
    out={}
    for arm,a in maps.items():
        # Raw max/dual controls retain official valid foreground, no ring loss.
        eligible=keep if arm in ('deep_max','raw_two_layer') else valid
        a=np.where(eligible,np.maximum(a,0),0)
        i=int(np.argmax(a));out[arm]={'score':float(a.flat[i]),'index':i,
            'eligible_count':int(eligible.sum()),'deep':float(d.flat[i]),'mid':float(m.flat[i]),
            'deep_closed':float(cd.flat[i]),'mid_closed':float(cm.flat[i]),
            'ring_kept':int(sum(keep[yy,xx] for yy in range(max(0,i//d.shape[1]-2),min(d.shape[0],i//d.shape[1]+3)) for xx in range(max(0,i%d.shape[1]-2),min(d.shape[1],i%d.shape[1]+3)) if max(abs(yy-i//d.shape[1]),abs(xx-i%d.shape[1]))==2)),
            'ring_slots':16}
    return out

def bindings(p):
    require(p['status']=='FROZEN','protocol is not frozen')
    source=Path(p['source_run'])
    for name,h in p['parent_sha256'].items():require(sha(source/name)==h,'parent '+name)
    require(sha(__file__)==p['script_sha256'],'script identity')
    return source

def predict(protocol,output):
    t=time.perf_counter();p=read(protocol);source=bindings(p)
    require(not output.exists(),'output must be new');output.mkdir(parents=True)
    manifest=read(source/'predictions/manifest.json');require(len(manifest)==504,'504 inputs')
    rows=[];bound={};times=[]
    # Calibration first; method is a fixed per-image transform, no learned state.
    for r in sorted(manifest,key=lambda r:(r['role']!='cal',r['class_name'],r['seed'],r['id'])):
        require(time.perf_counter()-t<p['cost_cap']['cpu_seconds'],'CPU wall cap')
        f=source/'predictions'/r['file'];require(sha(f)==r['sha256'],'prediction hash');bound[str(f)]=r['sha256']
        with np.load(f) as z:
            grids=z['grid_scores'];keep=z['keep'];official=float(z['image_scores'][0]);hw=z['grid_hw'].tolist()
            n=int(grids[0].size*.01);check=float(np.sort(grids[0].ravel())[-n:].mean())
            require(abs(check-official)<1e-12,'official readout parity')
            start=time.perf_counter();stats=statistics(grids,keep);times.append(time.perf_counter()-start)
        rows.append(dict(id=r['id'],image=r['image'],class_name=r['class_name'],seed=r['seed'],role=r['role'],
                         official_score=official,statistics=stats,grid_hw=hw,source_prediction=r['file']))
    save(output/'predictions.json',rows)
    for f,h in bound.items():require(sha(f)==h,'input changed')
    bindings(p)
    save(output/'prediction_seal.json',dict(status='SEALED_PRE_EVALUATION',protocol_sha256=sha(protocol),script_sha256=sha(__file__),
         predictions_sha256=sha(output/'predictions.json'),input_sha256=bound,records=len(rows),
         new_encoder_forwards=0,nearest_neighbor_calls=0,GT_decodes=0,fit_images=0,
         additional_normal_images=0,elapsed_seconds=time.perf_counter()-t,
         postprocess_all_six_arms_mean_ms=1000*float(np.mean(times)),
         timing_scope='CPU cache map transforms only; excludes encoder, NN, disk/hash, not end-to-end latency'))

def evaluate(protocol,run):
    t=time.perf_counter();p=read(protocol);source=bindings(p);seal=read(run/'prediction_seal.json')
    require(seal['protocol_sha256']==sha(protocol) and seal['predictions_sha256']==sha(run/'predictions.json'),'seal')
    out=run/'evaluation';require(not out.exists(),'evaluation must be new');out.mkdir()
    rows=read(run/'predictions.json');manifest=read(source/'predictions/manifest.json')
    lookup={(r['id'],r['seed']):r for r in manifest}
    # The only GT-derived inputs are the already audited display-grid fractions,
    # read after all scores have been sealed. No GT enters score or thresholds.
    spatial=Path(p['spatial_run']);receipt=read(spatial/'receipt.json')
    require(sha(spatial/'receipt.json')==p['spatial_receipt_sha256'],'spatial receipt')
    gt_cache={};thresholds={};cal_rows=[]
    for cls in p['classes']:
        for seed in p['seeds']:
            cal=[r for r in rows if r['role']=='cal' and r['class_name']==cls and r['seed']==seed]
            require(len(cal)==20 and all(lookup[r['id'],r['seed']]['label']==0 for r in cal),'cal20 normal-only')
            for arm in ARMS:
                values=[r['official_score'] if arm=='official' else r['statistics'][arm]['score'] for r in cal]
                threshold=float(np.quantile(values,.95,method='linear')) if arm=='official' else float(max(values))
                thresholds[cls,seed,arm]=threshold
                cal_rows.append(dict(class_name=cls,seed=seed,arm=arm,threshold=threshold,
                                     rule='linear_q95' if arm=='official' else 'strict_max20',
                                     maxima_ids=[r['id'] for r,v in zip(cal,values) if v==max(values)]))
    result=[]
    for r in rows:
        if r['role']!='query':continue
        meta=lookup[r['id'],r['seed']];y=int(meta['label']);cls=r['class_name'];seed=r['seed']
        base=r['official_score']>thresholds[cls,seed,'official']
        key=cls+('_A_' if y else '_N_')+Path(r['image']).stem
        if (key,seed) not in gt_cache:
            file='arrays/'+key+'.npz';require(sha(spatial/file)==receipt['output_sha256'][file],'GT diagnostic hash')
            with np.load(spatial/file) as z:gt_cache[key,seed]=z['gt_fraction_'+str(seed)].copy()
        frac=gt_cache[key,seed].ravel()
        for arm in ARMS:
            stat=r['statistics'].get(arm);score=r['official_score'] if stat is None else stat['score'];tau=thresholds[cls,seed,arm]
            rescue=False if stat is None else score>tau;alarm=bool(base or rescue)
            # Signed margin has a common zero threshold and avoids division by
            # zero for degenerate calibration scores. It is not a course score.
            margin=r['official_score']-thresholds[cls,seed,'official']
            if stat is not None:margin=max(margin,score-tau)
            result.append(dict(id=r['id'],class_name=cls,seed=seed,label=y,arm=arm,score=score,threshold=tau,
               baseline_alarm=bool(base),rescue_trigger=bool(rescue),alarm=alarm,joint_margin=margin,
               changed=bool(alarm!=base),witness_index=-1 if stat is None else stat['index'],
               witness_gt_fraction=0.0 if stat is None else float(frac[stat['index']]),
               witness_hits_gt=False if stat is None else bool(frac[stat['index']]>0),
               witness_ring_kept=-1 if stat is None else stat['ring_kept']))
    csvsave(out/'per_image.csv',result);save(out/'thresholds.json',cal_rows)
    summaries=[];groups=[]
    for arm in ARMS:
        require(time.perf_counter()-t<p['cost_cap']['cpu_seconds'],'CPU wall cap')
        rs=[r for r in result if r['arm']==arm];changes=[r for r in rs if r['changed']]
        summary=dict(arm=arm,FP=sum(r['alarm'] and not r['label'] for r in rs),FN=sum(not r['alarm'] and r['label'] for r in rs),
            rescued_FN=sum(r['changed'] and r['label'] for r in rs),new_FP=sum(r['changed'] and not r['label'] for r in rs),
            new_FN=sum(r['baseline_alarm'] and not r['alarm'] and r['label'] for r in rs),
            rescued_unique=sorted({r['id'] for r in changes if r['label']}),new_FP_unique=sorted({r['id'] for r in changes if not r['label']}),
            rescue_witness_hits=sum(r['changed'] and r['label'] and r['witness_hits_gt'] for r in rs),
            pixel_map_change='NONE; original official dense maps retained exactly')
        summary['pilot_empirical_pass']=bool(summary['rescued_FN']>0 and summary['new_FP']==0 and summary['new_FN']==0) if arm!='official' else None
        # Resample original identities, retaining all reference groups together.
        rng=np.random.default_rng(20261103);samples=[]
        strata=[[sorted({r['id'] for r in rs if r['class_name']==c and r['label']==y}),y] for c in p['classes'] for y in (0,1)]
        per_id={id:(sum(x['changed'] and x['label'] for x in rs if x['id']==id),sum(x['changed'] and not x['label'] for x in rs if x['id']==id)) for ids,_ in strata for id in ids}
        for _ in range(2000):
            sampled=[per_id[id] for ids,_ in strata for id in rng.choice(ids,len(ids),replace=True)]
            samples.append(np.sum(sampled,axis=0)/192)
        summary['paired_source_bootstrap95_recall_gain_FPR_increase']=np.quantile(samples,[.025,.975],axis=0).tolist()
        summaries.append(summary)
        for cls in p['classes']:
            for seed in p['seeds']:
                subset=[r for r in rs if r['class_name']==cls and r['seed']==seed]
                groups.append(dict(arm=arm,class_name=cls,seed=seed,FP=sum(r['alarm'] and not r['label'] for r in subset),FN=sum(not r['alarm'] and r['label'] for r in subset),
                    rescued_FN=sum(r['changed'] and r['label'] for r in subset),new_FP=sum(r['changed'] and not r['label'] for r in subset)))
    candidate=summaries[1];base=summaries[0];require(base['FP']==4 and base['FN']==51,'baseline count')
    candidate_set={(r['id'],r['seed']) for r in result if r['arm']=='c2pr' and r['changed'] and r['label']}
    control_sets={a:{(r['id'],r['seed']) for r in result if r['arm']==a and r['changed'] and r['label']} for a in ARMS[2:]}
    mechanism={a:dict(candidate_only=sorted(candidate_set-s),control_only=sorted(s-candidate_set)) for a,s in control_sets.items()}
    safe_controls=[s for s in summaries[2:] if s['new_FP']==0]
    mechanism_status='NOT_ESTABLISHED'
    if candidate['pilot_empirical_pass'] and safe_controls and all(candidate['rescued_FN']>s['rescued_FN'] for s in safe_controls):
        mechanism_status='PRELIMINARY_INCREMENT_OVER_SAFE_CONTROLS_NOT_CONFIRMATION'
    save(out/'summary.json',dict(mechanism_status=mechanism_status,status='COMPLETE_DEVELOPMENT_SCREEN',candidate='c2pr',arms=summaries,groups=groups,
        decision='EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if candidate['pilot_empirical_pass'] else 'NO_GO_FIXED_RECIPE',
        pairwise_rescue_sets=mechanism,scope='128 exposed development sources; 3 repeated references, not independent confirmation',
        caveat='Empirical zero-FP bootstrap [0,0] is not a population FPR upper bound. Cal20 strict maximum controls observed calibration rescue only, not population/test FPR. OR guarantees no lost baseline TP, not no new FP.',
        new_encoder_forwards=0,nearest_neighbor_calls=0))
    bindings(p);require(sha(run/'predictions.json')==seal['predictions_sha256'],'prediction mutated')
    save(out/'receipt.json',dict(status='COMPLETE',protocol_sha256=sha(protocol),prediction_seal_sha256=sha(run/'prediction_seal.json'),
        outputs={f.name:sha(f) for f in out.iterdir() if f.is_file()},GT_role='post-seal witness diagnostic only',pixel_maps='unchanged',
        new_encoder_forwards=0,nearest_neighbor_calls=0))

def selftest():
    z=np.zeros((9,9));z[4,4]=1
    require(closed(z)[4,4]==1,'isolated peak')
    z[:,4]=1;require(closed(z)[4,4]==0,'ridge rejected')
    require(np.max(closed(np.ones((9,9))))==0,'plateau rejected')
    z=np.zeros((9,9));z[0,0]=1;require(closed(z)[0,0]==0,'incomplete ring')
    d=np.zeros((9,9));m=d.copy();d[4,4]=1;m[4,4]=.25;grids=np.stack([d,(d+m)/2,d,d,d]);keep=np.ones_like(d,bool)
    s=statistics(grids,keep);require(s['c2pr']['score']==.5,'aligned joint closure');require(s['shifted_closed']['score']==0,'misaligned null')
    require(not (1>max([1]*20)),'strict ties')
    require(all((b or r)>=b for b in (False,True) for r in (False,True)),'OR TP preservation')
    require(statistics(grids,np.zeros_like(keep))['c2pr']['score']==0,'empty keep')
    print(json.dumps(dict(status='PASS',checks=9,new_encoder_forwards=0)))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['predict','evaluate','selftest']);a.add_argument('--protocol',type=Path);a.add_argument('--run',type=Path);x=a.parse_args()
    if x.mode=='selftest':selftest()
    elif x.mode=='predict':predict(x.protocol,x.run)
    else:evaluate(x.protocol,x.run)
