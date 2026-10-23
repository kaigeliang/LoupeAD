"""Exact full-bank NN with gradients recomputed only for selected references.

NN indices are detached by definition. Applying the same pointwise adapter to
each selected reference is the same chain rule as gathering a transformed bank,
without creating a full-bank autograd graph or its gather-backward scatter.
"""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from scripts.course import train_p3_dpm as base
from scripts.course import dpm_masked_backend as masked
from scripts.course.run_p3_dpm_data import WORK,key,check
from research.course.common import read,save,sha

def distances(model,x,bank,chunk=4096):
    q=model(x)
    with torch.no_grad():
        b=model(bank);indices=[]
        for block in q.detach().split(chunk,dim=1):indices.append((block@b.transpose(1,2)).argmax(2))
        idx=torch.cat(indices,1)
        selected=bank[idx]
        del b
    selected=F.normalize(selected+torch.bmm(torch.bmm(selected,model.V),model.U.transpose(1,2)),dim=-1)
    return (1-(q*selected).sum(-1)).clamp_min(0)

def score_maps(model,features,banks,keeps,fit,view_ids,chunk=4096):
    ids,inverse=torch.unique(view_ids,sorted=True,return_inverse=True)
    grids=[];count=len(ids);arms=len(model.U)
    for j,size in enumerate([32,48]):
        active=keeps[j][ids].reshape(-1).bool().nonzero().flatten()
        x=features[j][ids].reshape(-1,384)[active]
        values=distances(model,x,banks[j],chunk)
        d=torch.zeros((arms,count*size*size),device=x.device,dtype=x.dtype).index_copy(1,active,values).reshape(arms,count,size,size)
        if j==0:d=F.interpolate(d.reshape(arms*count,1,32,32),(48,48),mode='bilinear',align_corners=False).reshape(arms,count,48,48)
        grids.append((d-fit[j][0])/fit[j][1])
    return ((grids[0]+grids[1])/2)[:,inverse]

def verify():
    base.gpu();torch.cuda.set_per_process_memory_fraction(.2);results=[]
    for cls in read(base.MANIFEST)['classes']:
        features=[[],[]];keeps=[[],[]]
        for source in check()['splits'][cls]['train'][:4]:
            path=WORK/'synthetic'/cls/key(source)
            for j,size in enumerate([448,672]):
                features[j].append(torch.from_numpy(np.load(path/f'features_{size}.npy',mmap_mode='r')[:2].copy()).cuda())
                keeps[j].append(torch.from_numpy(np.load(path/f'keep_{size}.npy')).cuda()[None].expand(2,-1,-1))
        features=[torch.cat(f) for f in features];keeps=[torch.cat(k) for k in keeps]
        banks=base.bank(cls,17);model=base.MultiMetric(123).cuda();torch.manual_seed(101);model.V.data.normal_(std=.01);model.constrain()
        ids=torch.tensor([0,1,2,3,4,5,6,7,0,1,2,3],device='cuda');fit=[[.03,.02],[.04,.03]]
        weight=torch.linspace(.1,1,48*48,device='cuda').reshape(1,1,48,48)
        row=dict(class_name=cls,views=8,models=6);outputs=[];gradients=[]
        for name,fn in [('masked',masked.score_maps),('selected',score_maps)]:
            elapsed=[]
            for repeat in range(4):
                model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.time()
                result=fn(model,features,banks,keeps,fit,ids,1024);(result*weight).mean().backward();torch.cuda.synchronize()
                if repeat:elapsed.append(time.time()-start)
            row[name+'_seconds']=float(np.median(elapsed));outputs.append(result.detach().cpu())
            gradients.append([p.grad.detach().cpu().clone() for p in [model.U,model.V]]);del result
        torch.testing.assert_close(*outputs,atol=2e-5,rtol=2e-5)
        row['map_max_abs']=float((outputs[0]-outputs[1]).abs().max());row['gradient_max_abs']=[]
        for a,b in zip(*gradients):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4);row['gradient_max_abs'].append(float((a-b).abs().max()))
        print(json.dumps(row),flush=True);results.append(row)
        del features,keeps,banks,model;torch.cuda.empty_cache()
    save(base.OUT/'selected_reference_preflight.json',dict(status='PASS',source_sha256=sha(Path(__file__)),checks=results,
        original_training_protocol_sha256=sha(base.OUT/'training_protocol.json'),real_GT_decodes=0,
        changes='Full FP32 NN unchanged; pointwise reference adapter gradients evaluated for selected rows instead of full bank'))

def run(stage):
    p=read(base.OUT/'selected_reference_preflight.json');assert p['status']=='PASS' and p['source_sha256']==sha(Path(__file__))
    base.score_maps=score_maps;getattr(base,stage)()
if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    else:run(sys.argv[1])
