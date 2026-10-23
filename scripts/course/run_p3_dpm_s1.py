"""Conditional DPM real-data prediction; refuse to run unless S0 has passed.

No real GT masks or test labels are evaluated here. Predictions, normal fits,
thresholds and hashes are sealed before a separate evaluator can use labels.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,time,json,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from research.course.common import read,save,sha,key,MANIFEST
from research.course.p3_af import SEEDS,CONDITIONS,top,combine_grids,render,scale50
from research.course.p3_readout import normal_threshold
from scripts.course import run_p3_af as af
from scripts.course import train_p3_dpm as training
from scripts.course.run_p3_dpm_data import OUT,WORK,gpu,log
ARMS=tuple(f'M{i}' for i in range(8))

def gzread(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def gzsave(p,obj):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:f.write(json.dumps(obj,allow_nan=False).encode())
def raw_path(seed,cls,image,condition):return WORK/'s1_raw'/str(seed)/cls/(key(image+'|'+condition)+'.npz')
def feature_path(image,condition,size):return af.WORK/'features'/(key('|'.join(map(str,[image,condition,size,0,None])))+'.npz')

def check():
    assert read(OUT/'S0_gate.json')['status']=='GO','S1_NOT_AUTHORIZED_BY_S0'
    assert read(OUT/'independent_S0_audit.json')['status']=='PASS'
    p=read(OUT/'s1_protocol.json')
    for name,h in p['source_sha256'].items():assert sha(ROOT/name)==h,name
    assert sha(OUT/'S0_gate.json')==p['S0_gate_sha256']
    return p

def prepare():
    assert read(OUT/'S0_gate.json')['status']=='GO','S1_NOT_AUTHORIZED_BY_S0'
    assert read(OUT/'independent_S0_audit.json')['status']=='PASS'
    training.freeze_training()
    if (OUT/'s1_protocol.json').exists():check();return
    names=['scripts/course/run_p3_dpm_s1.py','scripts/course/train_p3_dpm.py','research/course/p3_dpm.py','research/course/p3_af.py',
        'research/course/p3_readout.py','research/course/common.py','scripts/course/run_p3_af.py']
    save(OUT/'s1_protocol.json',dict(status='FROZEN_BEFORE_REAL_PREDICTION',source_sha256={n:sha(ROOT/n) for n in names},
        S0_gate_sha256=sha(OUT/'S0_gate.json'),normal_groups=read(af.SPLIT)['classes'],arms=list(ARMS),
        seeds=list(SEEDS),conditions=list(CONDITIONS),batch_images=8,nn_chunk=4096,created_unix=time.time()))
    old={}
    for name in ['input_inventory.json.gz','new_feature_inventory.json.gz','additional_asset_inventory.json.gz','raw_inventory.json.gz']:
        old.update(gzread(af.OUT/name))
    needed=set()
    for cls,spec in read(MANIFEST)['classes'].items():
        for image,_,condition in af.raw_samples(spec):
            for size in [448,672]:needed.add(feature_path(image,condition,size))
            for seed in SEEDS:
                needed.add(af.raw_path(seed,cls,image,condition))
                if condition=='clean':needed.add(af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)[0])
    inventory={}
    for path in sorted(needed):
        name=str(path.relative_to(ROOT));h=sha(path)
        if name in old:assert old[name]==h,name
        else:assert h==read(path.with_suffix('.json'))['sha256'],name
        inventory[name]=h
    gzsave(OUT/'s1_input_inventory.json.gz',inventory)
    save(OUT/'s1_input_audit.json',dict(status='PASS',files=len(inventory),real_GT_decodes=0))

@torch.inference_mode()
def score():
    check();assert read(OUT/'s1_input_audit.json')['status']=='PASS';gpu();manifest=read(MANIFEST)
    for cls,spec in manifest['classes'].items():
        for seed in SEEDS:
            receipt=read(OUT/'training'/f'{cls}_{seed}.json');path=WORK/'models'/f'{cls}_{seed}.pt';assert sha(path)==receipt['checkpoint_sha256']
            state=torch.load(path,map_location='cpu',weights_only=False)['state']
            model=training.MultiMetric(count=7).cuda();model.U[1:].copy_(state['U']);model.V[1:].copy_(state['V'])
            banks=[model(b) for b in training.bank(cls,seed)]
            jobs=af.raw_samples(spec);start=time.time()
            for offset in range(0,len(jobs),8):
                group=jobs[offset:offset+8]
                if all(raw_path(seed,cls,x,c).with_suffix('.json').exists() for x,_,c in group):
                    for x,_,c in group:
                        p=raw_path(seed,cls,x,c);assert sha(p)==read(p.with_suffix('.json'))['sha256']
                    continue
                grids=[]
                for j,(size,grid) in enumerate([(448,32),(672,48)]):
                    arrays=[];keeps=[]
                    for image,_,condition in group:
                        with np.load(feature_path(image,condition,size)) as z:
                            arrays.append(z['features'].astype(np.float32));keeps.append(z['keep'].astype(bool))
                    f=F.normalize(torch.from_numpy(np.stack(arrays)).cuda(),dim=-1).reshape(-1,384)
                    keep=torch.from_numpy(np.stack(keeps)).cuda().reshape(-1);active=keep.nonzero().flatten()
                    q=model(f[active]);d=training.distances(q,banks[j])
                    full=torch.zeros((7,len(group)*grid*grid),device='cuda').index_copy(1,active,d)
                    grids.append(full.reshape(7,len(group),grid,grid).cpu().numpy())
                for i,(image,role,condition) in enumerate(group):
                    p=raw_path(seed,cls,image,condition);p.parent.mkdir(parents=True,exist_ok=True)
                    with np.load(af.raw_path(seed,cls,image,condition)) as old:
                        errors=[float(abs(grids[j][0,i]-old[n]).max()) for j,n in enumerate(['AD','A672'])]
                    assert max(errors)<2e-5,(cls,seed,image,condition,errors)
                    np.savez_compressed(p,low=grids[0][1:,i],high=grids[1][1:,i])
                    save(p.with_suffix('.json'),dict(image=image,role=role,condition=condition,sha256=sha(p),identity_errors=errors))
                if offset%80==0:log('S1_PREDICT',class_name=cls,seed=seed,completed=offset+len(group),total=len(jobs))
            save(OUT/'s1_prediction_cost'/f'{cls}_{seed}.json',dict(seconds=time.time()-start,images=len(jobs),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
            del model,banks;torch.cuda.empty_cache()

def finalize():
    protocol=check();splits=protocol['normal_groups'];manifest=read(MANIFEST)
    previous=gzread(af.OUT/'scores.json.gz');old={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in previous}
    fits={};thresholds={};records=[];inventory={}
    for cls,spec in manifest['classes'].items():
        fits[cls]={};thresholds[cls]={}
        for seed in SEEDS:
            fit={a:{} for a in ARMS[2:]}
            for ai,arm in enumerate(ARMS[2:]):
                for name in ['low','high']:
                    values=[]
                    for image in splits[cls]['normal_fit']:
                        with np.load(raw_path(seed,cls,image,'clean')) as z:values.append(top(z[name][ai]))
                    fit[arm][name]=scale50(values)
            fits[cls][str(seed)]=fit;rr=[]
            for image,role,condition in af.raw_samples(spec):
                p=raw_path(seed,cls,image,condition);h=sha(p);assert h==read(p.with_suffix('.json'))['sha256'];inventory[str(p.relative_to(ROOT))]=h
                base=old[cls,seed,image,condition]['scores'];scores=dict(M0=base['AD_P'],M1=base['Amulti'])
                with np.load(p) as z:
                    for ai,arm in enumerate(ARMS[2:]):
                        scores[arm]=top(combine_grids(z['low'][ai],z['high'][ai],fit[arm]['low'],fit[arm]['high'],48))
                rr.append(dict(class_name=cls,seed=seed,image=image,role=role,condition=condition,scores=scores,global_scores=scores))
            thresholds[cls][str(seed)]={arm:normal_threshold([r['scores'][arm] for r in rr if r['condition']=='clean' and r['image'] in splits[cls]['normal_threshold']]) for arm in ARMS}
            records.extend(rr)
    assert len(records)==13320
    save(OUT/'normal_fits.json',fits);save(OUT/'thresholds.json',thresholds);gzsave(OUT/'scores.json.gz',records);gzsave(OUT/'s1_raw_inventory.json.gz',inventory)
    save(OUT/'score_receipt.json',dict(status='SCORES_FROZEN_BEFORE_LABEL_EVALUATION',records=len(records),
        scores_sha256=sha(OUT/'scores.json.gz'),fits_sha256=sha(OUT/'normal_fits.json'),thresholds_sha256=sha(OUT/'thresholds.json'),
        raw_inventory_sha256=sha(OUT/'s1_raw_inventory.json.gz'),real_GT_decodes=0,new_forwards=0,finished_unix=time.time()))

def load_maps(cls,seed,image,condition,fit):
    oldfit=read(af.OUT/'normal_fits.json')[cls][str(seed)]
    with np.load(af.raw_path(seed,cls,image,condition)) as z:
        olda=combine_grids(z['AD'],z['A672'],oldfit['AD'],oldfit['A672'],48);base=render(z['AD'])
    if condition=='clean':
        p,_=af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)
        with np.load(p) as z:base=z['map'].copy()
    result=dict(M0=base,M1=render(olda))
    with np.load(raw_path(seed,cls,image,condition)) as z:
        for ai,arm in enumerate(ARMS[2:]):result[arm]=render(combine_grids(z['low'][ai],z['high'][ai],fit[arm]['low'],fit[arm]['high'],48))
    return result

if __name__=='__main__':globals()[sys.argv[1]]()
