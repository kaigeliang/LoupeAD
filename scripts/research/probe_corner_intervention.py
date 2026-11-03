"""Bounded corner intervention on archived supervised global probe.

Usage: script PROTOCOL BASE OLD_RESULT CACHE PROJECT NEW_OUTPUT_DIR
"""
import os
os.environ['XFORMERS_DISABLED']='1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='4'
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

pp,bp,oldp,cache,root,out=map(Path,sys.argv[1:])
assert not out.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(pp.read_text());b=json.loads(bp.read_text());old=json.loads(oldp.read_text())
assert sha(bp)==p['base_protocol_sha256'] and sha(oldp)==p['old_probe_result_sha256']
assert sha(cache/'receipt.json')==p['encoding_receipt_sha256']
for path,digest in b['source_code_sha256'].items():assert sha(root/path)==digest
assert sha(root/'weights/dinov2_vits14_pretrain.pth')==b['weights_sha256']
cases=b['cases'];assert len(cases)==1202
files={r['image']:r for r in json.loads((cache/'receipt.json').read_text())['records']}
raw=root/'data/visa12/raw'
for c in cases:assert sha(raw/c['image'])==c['image_sha256']
out.mkdir()
start=time.monotonic()

def global_feature(x):
    x=x.astype(np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True)
    x=x.astype(np.float32).astype(np.float64).mean(0)
    return x/np.linalg.norm(x)

original=[]
for c in cases:
    path=cache/files[c['image']]['file'];assert sha(path)==files[c['image']]['sha256']
    with np.load(path) as z:original.append(global_feature(z['features']))
original=np.array(original)
params={};models=[];baseline=np.zeros(len(cases));max_error=0.
old_scores={r['image']:r['score'] for r in old['rows'] if r['arm']=='unit_global_mean_feature_repeated'}
cats=sorted({c['category'] for c in cases})
for cat in cats:
    for fold in range(5):
        train=[i for i,c in enumerate(cases) if c['category']==cat and c['fold']!=fold]
        test=[i for i,c in enumerate(cases) if c['category']==cat and c['fold']==fold]
        x=original[train];y=np.array([cases[i]['label']*.5 for i in train])
        mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1
        z=(x-mean)/scale;ym=y.mean()
        coef=np.linalg.solve(z.T@z/len(train)+.01*np.eye(384),z.T@(y-ym)/len(train))
        params[cat,fold]=(mean,scale,coef,ym)
        baseline[test]=((original[test]-mean)/scale)@coef+ym
        models.append(dict(category=cat,fold=fold,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=float(ym)))
for i,c in enumerate(cases):max_error=max(max_error,abs(baseline[i]-old_scores[c['image']]))
assert max_error<=1e-7, max_error
print('ORIGINAL_HEAD_PARITY_PASS '+str(max_error),flush=True)
donors=[]
for c in cases:
    donors.append([min([d for d in cases if d['category']==c['category'] and d['fold']!=c['fold'] and d['label']==label],key=lambda d:hashlib.sha256(('corner-donor17|'+c['image']+'|'+d['image']).encode()).hexdigest())['image'] for label in (0,1)])
(out/'head_and_donors.json').write_text(json.dumps(dict(protocol_sha256=sha(pp),models=models,donors=donors,images=[c['image'] for c in cases],baseline=baseline.tolist(),original_head_max_error=max_error),indent=2)+'\n')
sys.path.insert(0,str(root))
import torch
from torchvision.transforms import functional as TF
from research.course.visa12_baselines.models import load_dino
torch.set_num_threads(4);torch.manual_seed(17)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=load_dino()

def rgb(path):
    with Image.open(raw/path) as im:return np.asarray(im.convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()

def encode(a):
    tensor=TF.normalize(TF.to_tensor(a),(.485,.456,.406),(.229,.224,.225))
    return global_feature(model.extract_features(tensor))

sentinels={min([c['image'] for c in cases if c['category']==cat and c['label']==label]) for cat in cats for label in (0,1)}
rows=[];vectors=[];encoder_error=0.;forward=0;protected_pixels=True
with torch.inference_mode():
    for i,c in enumerate(cases):
        a=rgb(c['image']);mean,scale,coef,ym=params[c['category'],c['fold']]
        if c['image'] in sentinels:
            v=encode(a);forward+=1
            encoder_error=max(encoder_error,float(np.max(np.abs(v-original[i]))))
            assert encoder_error<=1e-6
        scores=[]
        for donor in donors[i]:
            d=rgb(donor);edited=a.copy()
            for y,x in ((0,0),(0,432),(432,0),(432,432)):edited[y:y+16,x:x+16]=d[y:y+16,x:x+16]
            difference=np.any(edited!=a,axis=2)
            for y,x in ((0,0),(0,432),(432,0),(432,432)):difference[y:y+16,x:x+16]=False
            assert not difference.any()
            v=encode(edited);forward+=1;vectors.append(v)
            scores.append(float(((v-mean)/scale)@coef+ym))
        rows.append(dict(image=c['image'],category=c['category'],label=c['label'],fold=c['fold'],baseline=float(baseline[i]),normal_donor=donors[i][0],anomaly_donor=donors[i][1],normal_donor_score=scores[0],anomaly_donor_score=scores[1]))
        assert forward<=2416 and time.monotonic()-start<p['budget']['max_seconds']
        assert torch.cuda.max_memory_allocated()<=p['budget']['max_allocated_bytes']
        if (i+1)%200==0:print(json.dumps(dict(images=i+1,forward=forward,elapsed=time.monotonic()-start)),flush=True)
assert forward==2416
summaries=[];eligible=[]
for cat in cats:
    rs=[r for r in rows if r['category']==cat];std=float(np.std([r['baseline'] for r in rs]));assert std>0
    groups=[]
    for label in (0,1):
        vs=[r for r in rs if r['label']==label]
        delta=np.array([r['anomaly_donor_score']-r['normal_donor_score'] for r in vs])
        groups.append(dict(label=label,n=len(vs),median_label_effect_std=float(np.median(delta)/std),positive_fraction=float(np.mean(delta>0)),median_abs_normal_donor_shift_std=float(np.median([abs(r['normal_donor_score']-r['baseline']) for r in vs])/std),median_abs_anomaly_donor_shift_std=float(np.median([abs(r['anomaly_donor_score']-r['baseline']) for r in vs])/std)))
    if all(g['median_label_effect_std']>=.05 for g in groups):eligible.append(cat)
    summaries.append(dict(category=cat,baseline_std=std,groups=groups,aucs={key:float(roc_auc_score([r['label'] for r in rs],[r[key] for r in rs])) for key in ('baseline','normal_donor_score','anomaly_donor_score')}))
np.savez(out/'global_features.npz',original=original,edited=np.array(vectors).reshape(1202,2,384))
result=dict(status='DIAGNOSTIC_RELIANCE_FOLLOWUP' if len(eligible)>=3 else 'TINY_CORNER_RECIPE_STOP',protocol_sha256=sha(pp),script_sha256=sha(__file__),head_and_donors_sha256=sha(out/'head_and_donors.json'),vectors_sha256=sha(out/'global_features.npz'),original_head_max_error=max_error,encoder_parity_max_error=encoder_error,forward_count=forward,elapsed_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),unchanged_outside_corners=True,eligible_categories=eligible,summaries=summaries,rows=rows,limits=p['limits'])
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
assert sum(f.stat().st_size for f in out.iterdir())<=p['budget']['max_output_bytes']
print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
