#!/usr/bin/env python3
"""Normal-reference product support and input-sensitivity rescue, fixed pilot.

Gradient mass measures local sensitivity, not causal or semantic attribution.
Prediction never opens defect masks. The original score and keep are frozen.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
from scipy import ndimage

ARMS = ['raw_two_layer', 'raw_top2', 'location_full', 'location_top2',
        'product_gradient', 'shifted_gradient', 'gradient_magnitude', 'location_old_threshold']
MEAN = np.array([.485, .456, .406], np.float32)[:, None, None]
STD = np.array([.229, .224, .225], np.float32)[:, None, None]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def border(rgb):
    h, w = rgb.shape[:2]; y = max(1, int(h*.05)); x = max(1, int(w*.05))
    mask = np.ones((h,w), bool); mask[y:-y,x:-x] = False
    return rgb[mask]


def support_rule(images):
    pixels = np.concatenate([border(x) for x in images])
    center = np.median(pixels, axis=0)
    scale = np.maximum(1.4826*np.median(abs(pixels-center), axis=0), .02)
    distances = np.sqrt(np.sum(((pixels-center)/scale)**2, axis=1))
    return dict(center=center.tolist(), scale=scale.tolist(), threshold=float(np.quantile(distances,.99)))


def support(rgb, rule):
    d = np.sqrt(np.sum(((rgb-np.array(rule['center']))/np.array(rule['scale']))**2, axis=2))
    mask = ndimage.binary_closing(d > rule['threshold'], structure=np.ones((3,3)))
    mask = ndimage.binary_fill_holes(mask)
    cc, n = ndimage.label(mask); size = np.bincount(cc.ravel())
    good = size >= .01*mask.size; good[0] = False
    return good[cc]


def top_indices(raw, keep):
    valid = np.flatnonzero(keep)
    return valid[np.argsort(-raw.ravel()[valid], kind='stable')[:2]]


def build_maps(raw, mask, indices, gradient_mass):
    h,w = raw.shape
    loc = mask.reshape(h,14,w,14).mean(axis=(1,3))
    shifted = np.roll(mask, (mask.shape[0]//2,mask.shape[1]//2), axis=(0,1))
    out = np.zeros((len(ARMS), h*w), np.float64)
    out[0] = raw.ravel(); out[1,indices] = raw.ravel()[indices]
    out[2] = raw.ravel()*loc.ravel(); out[3,indices] = out[2,indices]
    mass = gradient_mass.sum(axis=(1,2)); informative = mass > 1e-12
    alpha = np.ones(len(indices)); wrong = np.ones(len(indices))
    alpha[informative] = gradient_mass[informative][:,mask].sum(1)/mass[informative]
    wrong[informative] = gradient_mass[informative][:,shifted].sum(1)/mass[informative]
    out[4,indices] = raw.ravel()[indices]*alpha
    out[5,indices] = raw.ravel()[indices]*wrong
    out[6,indices] = raw.ravel()[indices]*mass/(1+mass)
    out[7] = out[2]
    return out.reshape((len(ARMS),h,w)), dict(alpha=alpha.tolist(), shifted_alpha=wrong.tolist(),
        total_mass=mass.tolist(), informative=informative.tolist(), support_fraction=float(mask.mean()),
        location_at_top=loc.ravel()[indices].tolist())


def predict(protocol, output):
    p=read(protocol); require(p['status']=='FROZEN' and p['arms']==ARMS,'protocol')
    require(sha(__file__)==p['runner_sha256'], 'source identity')
    require(not output.exists(),'new output'); output.mkdir(parents=True)
    (output/'maps').mkdir(); (output/'gradients').mkdir()
    start=time.monotonic(); bindings={}
    def verify(path, h):
        if str(path) not in bindings:
            require(sha(path)==h, 'input identity '+str(path)); bindings[str(path)]=h
    parent=Path(p['source_run']); root=Path(p['data_root'])
    for f,h in p['parent_sha256'].items(): verify(parent/f,h)
    pp=read(parent/'protocol.json'); asset=Path(pp['asset_root'])
    for f,h in pp['asset_sha256'].items(): verify(asset/f,h)
    cohort=read(parent/'cohort.json'); meta=read(parent/'predictions/manifest.json')
    fm={x['file']:x for x in read(parent/'feature_manifest.json')}
    banks=read(parent/'bank_manifest.json')
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    import torch
    import cv2
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False; torch.cuda.reset_peak_memory_stats()
    model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    require(not model.model.training and not any(x.requires_grad for x in model.model.parameters()),'frozen eval')
    std=torch.tensor(STD,device='cuda')[None]; mean=torch.tensor(MEAN,device='cuda')[None]
    counts=dict(forward=0,backward=0); rows=[]; qualification=[]; rules={}; max_parity=0.
    def guard():
        require(time.monotonic()-start<p['wall_seconds'],'wall budget')
        require(sum(counts.values())<p['operation_cap'],'operation budget')
        require(torch.cuda.max_memory_allocated()<p['gpu_bytes'],'memory budget')
    def tick(kind, reason):
        guard(); counts[kind]+=1
        with (output/'operations.jsonl').open('a') as f:
            f.write(json.dumps(dict(kind=kind,reason=reason,counts=counts.copy()))+'\n'); f.flush(); os.fsync(f.fileno())
    def prep(name):
        verify(root/name,cohort['identities'][name]['sha256'])
        rgb=cv2.cvtColor(cv2.imread(str(root/name)),cv2.COLOR_BGR2RGB)
        t,grid=model.prepare_image(rgb)
        arr=(t.numpy()*STD+MEAN).transpose(1,2,0)
        return t,grid,arr
    # K4-only model of the border color; this seal precedes any query/GT inference.
    for cls in p['classes']:
        for seed in p['seeds']:
            refs=cohort['references'][cls][str(seed)]
            rules[cls+'|'+str(seed)]=dict(**support_rule([prep(x)[2] for x in refs]),references=refs)
    save(output/'support_rules.json',rules)
    def features(t, reason):
        tick('forward',reason)
        feat=model.model.get_intermediate_layers(t,n=[5,11],norm=True)
        return tuple(torch.nn.functional.normalize(a[0],dim=1) for a in feat)
    def fixed_score(feat, index, vertices):
        a=((feat[0][index]-vertices[0])**2).sum()/2
        b=((feat[1][index]-vertices[1])**2).sum()/2
        return torch.sqrt(torch.clamp(a*b,min=1e-20))
    def vjp(score, t, reason, retain=True):
        tick('backward',reason)
        return torch.autograd.grad(score,t,retain_graph=retain)[0]
    qual_names=[]
    for cls in p['classes']:
        qual_names+=sorted({r['id'] for r in meta if r['class_name']==cls and r['role']=='query' and '/Normal/' in r['id']})[:2]
    save(output/'qualification_selection.json',dict(images=qual_names,rule='first2 query Normal paths per class, seed0',labels_not_used_for_tuning=True))
    for cls in p['classes']:
        bank_tensors={}
        for seed in p['seeds']:
            br=next(r for r in banks if r['class_name']==cls and r['seed']==seed)
            verify(parent/br['file'],br['sha256'])
            with np.load(parent/br['file']) as z:
                bank_tensors[seed]=(torch.tensor(z['mid'],device='cuda'),torch.tensor(z['deep'],device='cuda'))
        names=sorted({r['id'] for r in meta if r['class_name']==cls})
        # Qualify first, independently of outcome scores. Do not tune after failure.
        def load_record(r):
            verify(parent/'predictions'/r['file'],r['sha256'])
            verify(parent/r['feature_file'],fm[r['feature_file']]['sha256'])
            with np.load(parent/'predictions'/r['file']) as z:
                deep=z['grid_scores'][0].astype(np.float64)
                raw=np.sqrt(deep*np.maximum(2*z['grid_scores'][1].astype(np.float64)-deep,0))
                return raw,z['keep'].astype(bool),float(z['image_scores'][0])
        def nearest(feat,seed,index):
            vertices=[]; ids=[]
            with torch.no_grad():
                for q,bank in zip(feat,bank_tensors[seed]):
                    dist=((bank-q[index])**2).sum(1)
                    i=int(dist.argmin()); ids.append(i); vertices.append(bank[i].detach())
            return vertices,ids
        for name in [n for n in qual_names if n.startswith(cls+'/')]:
            r=next(x for x in meta if x['id']==name and x['seed']==0)
            raw,keep,_=load_record(r); index=int(top_indices(raw,keep)[0])
            t,grid,rgb=prep(name); mask=support(rgb,rules[cls+'|0'])
            require(.001<mask.mean()<.999,'qualification nondegenerate support')
            x=t[None].cuda().requires_grad_(True); feat=features(x,'qualification|'+name)
            with np.load(parent/r['feature_file']) as z:
                parity=max(float(np.max(abs(a.detach().cpu().numpy()-z[k]))) for a,k in zip(feat,['mid','deep']))
            require(parity<=2e-5,'qualification feature parity')
            vertices,ids=nearest(feat,0,index); s=fixed_score(feat,index,vertices)
            g=vjp(s,x,'qualification|'+name,False); grgb=g/std
            require(bool(torch.isfinite(s).all() and torch.isfinite(g).all() and torch.isfinite(grgb).all()),'finite qualification gradient')
            with torch.no_grad():
                identity=float(fixed_score(features(x.detach(),'identity|'+name),index,vertices))
            require(abs(identity-float(s))<=2e-5,'identity repeat')
            checks=[]
            for region_name,region in [('product',mask),('background',~mask)]:
                d=grgb.sign()*torch.tensor(region,device='cuda')[None,None]
                require(float((d*d).sum())>0,'nonzero qualification direction')
                # Numerical-check scale only; candidate gradient mass is unchanged.
                norm=torch.linalg.vector_norm(d) if p.get('qualification_direction_norm')=='L2' else torch.sqrt((d*d).mean())
                d=d/norm
                expected=float((grgb*d).sum()); require(np.isfinite(expected),'finite AD'); fd=[]
                for eps in p['qualification_eps']:
                    vals=[]
                    for sign in [-1,1]:
                        with torch.no_grad():
                            q=features(x.detach()+sign*eps*d/std,'finite_difference|'+name+'|'+region_name)
                            vals.append(float(fixed_score(q,index,vertices)))
                    require(np.isfinite(vals).all(),'finite FD values')
                    observed=(vals[1]-vals[0])/(2*eps)
                    require(np.isfinite(observed),'finite FD derivative')
                    passed=abs(observed-expected)<=p['fd_atol']+p['fd_rtol']*abs(expected)
                    fd.append(dict(eps=eps,observed=observed,expected=expected,passed=passed,values=vals))
                checks.append(dict(region=region_name,checks=fd,direction_L2=float(torch.linalg.vector_norm(d))))
            qualification.append(dict(image=name,index=index,nn_indices=ids,score=float(s),identity=identity,
                support_fraction=float(mask.mean()),feature_parity=parity,directions=checks))
            del x,feat,g,grgb,s
        # All four must be qualified BEFORE main prediction, so finish other class qualification first.
        del bank_tensors
    passed=sum(z['checks'][-1]['passed'] for q in qualification for z in q['directions'])
    qr=dict(status='PASS' if passed>=7 else 'STOP_QUALIFICATION',passed_directions=passed,total_directions=8,
            rows=qualification,counts=counts.copy())
    save(output/'qualification.json',qr)
    require(qr['status']=='PASS','STOP_QUALIFICATION')
    for cls in p['classes']:
        bank_tensors={}
        for seed in p['seeds']:
            br=next(r for r in banks if r['class_name']==cls and r['seed']==seed)
            with np.load(parent/br['file']) as z:
                bank_tensors[seed]=(torch.tensor(z['mid'],device='cuda'),torch.tensor(z['deep'],device='cuda'))
        names=sorted({r['id'] for r in meta if r['class_name']==cls})
        for no,name in enumerate(names):
            records=sorted((r for r in meta if r['id']==name),key=lambda r:r['seed'])
            t,grid,rgb=prep(name); x=t[None].cuda().requires_grad_(True)
            feat=features(x,name)
            with np.load(parent/records[0]['feature_file']) as z:
                parity=max(float(np.max(abs(a.detach().cpu().numpy()-z[k]))) for a,k in zip(feat,['mid','deep']))
            max_parity=max(max_parity,parity); require(parity<=2e-5,'feature parity')
            for r in records:
                seed=r['seed']; raw,keep,official=load_record(r)
                require(raw.shape==tuple(grid),'grid geometry')
                ix=top_indices(raw,keep); mask=support(rgb,rules[cls+'|'+str(seed)])
                grads=[]; nn=[]; grad_scores=[]
                for index in ix:
                    vertices,ids=nearest(feat,seed,int(index)); nn.append(ids)
                    s=fixed_score(feat,int(index),vertices)
                    err=abs(float(s)-raw.ravel()[index]); require(err<=2e-5,'score parity')
                    grad_scores.append(float(s))
                    g=vjp(s,x,name+'|'+str(seed)+'|'+str(index))
                    mass=(g/std).abs().sum(dim=1)[0].detach().cpu().numpy().astype(np.float64)
                    require(np.isfinite(mass).all(),'finite gradient'); grads.append(mass)
                grads=np.stack(grads); maps,diag=build_maps(raw,mask,ix,grads)
                path=output/'maps'/r['file']
                np.savez_compressed(path,maps=maps,keep=keep,indices=ix,mask=mask,nn=np.array(nn))
                gp=output/'gradients'/r['file'];np.savez_compressed(gp,mass=grads)
                rows.append(dict(id=name,image=name,class_name=cls,seed=seed,role=r['role'],
                    official_score=official,scores=maps.reshape(len(ARMS),-1).max(1).tolist(),
                    witnesses=maps.reshape(len(ARMS),-1).argmax(1).tolist(),grid_hw=list(grid),
                    file='maps/'+r['file'],sha256=sha(path),gradient_file='gradients/'+r['file'],
                    gradient_sha256=sha(gp),top_indices=ix.tolist(),nn_indices=nn,
                    feature_parity=parity,gradient_scores=grad_scores,**diag))
            del x,feat,g,s
            if no%10==0:print(json.dumps(dict(class_name=cls,images=no+1,records=len(rows),counts=counts,seconds=time.monotonic()-start)),flush=True)
        del bank_tensors
    require(len(rows)==504,'all predictions')
    thresholds=[]
    for cls in p['classes']:
        for seed in p['seeds']:
            cal=[r for r in rows if r['class_name']==cls and r['seed']==seed and r['role']=='cal']
            require(len(cal)==20,'cal20')
            values=np.max([r['scores'] for r in cal],axis=0);values[-1]=values[0]
            thresholds.append(dict(class_name=cls,seed=seed,cal_ids=[r['id'] for r in cal],
                official=float(np.quantile([r['official_score'] for r in cal],.95,method='linear')),
                rescue=dict(zip(ARMS,values.tolist()))))
    save(output/'predictions.json',rows);save(output/'thresholds.json',thresholds)
    for f,h in bindings.items():require(sha(f)==h,'input changed')
    torch.cuda.synchronize(); guard()
    require(counts==dict(forward=p['planned_forward'],backward=p['planned_backward']),'planned operation totals')
    save(output/'prediction_seal.json',dict(status='SEALED_BEFORE_LABEL_EVALUATION',
        protocol_sha256=sha(protocol),runner_sha256=sha(__file__),predictions_sha256=sha(output/'predictions.json'),
        thresholds_sha256=sha(output/'thresholds.json'),support_rules_sha256=sha(output/'support_rules.json'),
        qualification_sha256=sha(output/'qualification.json'),operations_sha256=sha(output/'operations.jsonl'),input_sha256=bindings,counts=counts,
        GT_decodes=0,training_updates=0,records=len(rows),max_feature_parity=max_parity,
        seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        exposure='historically exposed development; not untouched confirmation'))


def selftest():
    raw=np.array([[1.,2.],[3.,4.]])
    mask=np.zeros((28,28),bool);mask[14:,:]=True
    ix=top_indices(raw,np.ones(4,bool));require(ix.tolist()==[3,2],'deterministic top2')
    g=np.zeros((2,28,28));g[0,14:,:]=1;g[1,:14,:]=1
    maps,d=build_maps(raw,mask,ix,g)
    require(d['alpha']==[1.,0.] and d['shifted_alpha']==[0.,1.],'attribution fractions')
    require(maps[4].max()==4 and maps[5].max()==3,'controls differ')
    require(np.all(maps[2]<=raw) and np.array_equal(maps[7],maps[2]),'mask contraction')
    _,d=build_maps(raw,mask,ix,np.zeros_like(g));require(d['alpha']==[1.,1.],'zero gradient fallback')
    ties=top_indices(np.ones((2,2)),np.ones(4,bool));require(ties.tolist()==[0,1],'row-major ties')
    im=np.ones((100,100,3));im[20:80,20:80]=.4
    rule=support_rule([im]*4);m=support(im,rule)
    require(m[50,50] and not m[0,0] and .3<m.mean()<.4,'K4-only support')
    print('7 behavioral checks passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--protocol',type=Path);parser.add_argument('--output',type=Path);a=parser.parse_args()
    if a.selftest:selftest()
    else:
        try:predict(a.protocol,a.output)
        except Exception:
            if a.output and a.output.exists():
                with (a.output/'failure.txt').open('x') as f:f.write(traceback.format_exc())
            raise
