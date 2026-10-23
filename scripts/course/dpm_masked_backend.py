"""Exact foreground-query scheduling for DPM; the frozen trainer stays intact.

The original trainer multiplies distances by the fixed binary keep mask before
readout. A pointwise metric permits omitting those zero-weight query rows.
Reference banks and FP32 nearest-neighbour searches remain complete.
"""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from scripts.course import train_p3_dpm as base
from research.course.common import read,save,sha

def score_maps(model,features,banks,keeps,fit,view_ids,chunk=4096):
    ids,inverse=torch.unique(view_ids,sorted=True,return_inverse=True)
    grids=[];count=len(ids);arms=len(model.U)
    for j,size in enumerate([32,48]):
        keep=keeps[j][ids].reshape(-1).bool()
        active=keep.nonzero().flatten()
        q=model(features[j][ids].reshape(-1,384)[active])
        b=model(banks[j])
        values=base.distances(q,b,chunk) if len(active) else q.sum(-1)
        d=torch.zeros((arms,count*size*size),device=q.device,dtype=q.dtype).index_copy(1,active,values)
        d=d.reshape(arms,count,size,size)
        if j==0:
            d=F.interpolate(d.reshape(arms*count,1,32,32),(48,48),mode='bilinear',align_corners=False).reshape(arms,count,48,48)
        grids.append((d-fit[j][0])/fit[j][1])
    return ((grids[0]+grids[1])/2)[:,inverse]

def verify():
    """Real normal queries/full banks with a nonidentity bounded adapter."""
    import numpy as np
    from scripts.course.run_p3_dpm_data import WORK,key,check
    base.freeze_training();base.gpu();results=[]
    for cls in read(base.MANIFEST)['classes']:
        source=check()['splits'][cls]['train'][0]
        directory=WORK/'synthetic'/cls/key(source)
        features=[];keeps=[]
        for size in [448,672]:
            features.append(torch.from_numpy(np.load(directory/f'features_{size}.npy',mmap_mode='r')[:2].copy()).cuda())
            keeps.append(torch.from_numpy(np.load(directory/f'keep_{size}.npy')).cuda()[None].expand(2,-1,-1))
        banks=base.bank(cls,17);model=base.MultiMetric(123,count=1).cuda()
        torch.manual_seed(101);model.V.data.normal_(std=.01);model.constrain()
        ids=torch.tensor([0,1,0],device='cuda');fit=[[.03,.02],[.04,.03]]
        weight=torch.linspace(.1,1,48*48,device='cuda').reshape(1,1,48,48)
        row=dict(class_name=cls,source=source,bank_sizes=[len(x) for x in banks],active_fraction=[float(x.float().mean()) for x in keeps])
        outputs=[];gradients=[]
        for label,fn in [('original',base.score_maps),('masked',score_maps)]:
            model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.time()
            result=fn(model,features,banks,keeps,fit,ids,1024)
            (result*weight).mean().backward();torch.cuda.synchronize()
            row[label+'_seconds']=time.time()-start
            outputs.append(result.detach().cpu());gradients.append([x.grad.detach().cpu().clone() for x in [model.U,model.V]])
            del result
        torch.testing.assert_close(outputs[0],outputs[1],atol=2e-5,rtol=2e-5)
        row['map_max_abs']=float((outputs[0]-outputs[1]).abs().max())
        row['gradient_max_abs']=[]
        for a,b in zip(*gradients):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
            row['gradient_max_abs'].append(float((a-b).abs().max()))
        results.append(row);print(json.dumps(row),flush=True)
        del features,keeps,banks,model;torch.cuda.empty_cache()
    save(base.OUT/'masked_backend_preflight.json',dict(status='PASS',real_GT_decodes=0,
        source_sha256=sha(Path(__file__)),original_training_protocol_sha256=sha(base.OUT/'training_protocol.json'),
        changes='Skip only fixed-mask zero query rows; exact FP32 full banks; original batch and 1000 updates',
        checks=results,created_unix=time.time()))

def run(stage):
    p=read(base.OUT/'masked_backend_preflight.json')
    assert p['status']=='PASS' and p['source_sha256']==sha(Path(__file__))
    base.score_maps=score_maps
    getattr(base,stage)()

if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    else:run(sys.argv[1])
