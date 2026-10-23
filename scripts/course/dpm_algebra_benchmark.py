"""Normal-only speed experiment, never selected without an equivalence receipt.

Exact real-arithmetic expansion of residual dot products. This script does not
train or change the active scheduler; it reports FP32 roundoff and NN agreement.
"""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from scripts.course import train_p3_dpm as base
from scripts.course.run_p3_dpm_data import WORK,key,check
from research.course.common import save,read,sha

def expanded_indices(x,y,model,chunk=1024):
    with torch.no_grad():
        u=model.U.detach();v=model.V.detach();n=len(u)
        xx=x[None].expand(n,-1,-1);yy=y[None].expand(n,-1,-1)
        xv=xx@v;xu=xx@u;yv=yy@v;yu=yy@u
        uu=u.transpose(1,2)@u
        left=xu+xv@uu
        nx=(xx+xv@u.transpose(1,2)).norm(dim=-1).clamp_min(1e-12)
        ny=(yy+yv@u.transpose(1,2)).norm(dim=-1).clamp_min(1e-12)
        result=[]
        for s in range(0,len(x),chunk):
            common=x[s:s+chunk]@y.T
            dot=xv[:,s:s+chunk]@yu.transpose(1,2)
            dot.add_(left[:,s:s+chunk]@yv.transpose(1,2))
            dot.add_(common[None]);dot.div_(nx[:,s:s+chunk,None]);dot.div_(ny[:,None])
            result.append(dot.argmax(-1))
        return torch.cat(result,1)

def run():
    base.gpu();results=[]
    for cls in read(base.MANIFEST)['classes']:
        features=[]
        for source in check()['splits'][cls]['train'][:4]:
            p=WORK/'synthetic'/cls/key(source)
            a=np.load(p/'features_672.npy',mmap_mode='r')[:2].copy();keep=np.load(p/'keep_672.npy').ravel().astype(bool)
            features.append(torch.from_numpy(a[:,keep].reshape(-1,384)).cuda())
        x=torch.cat(features);y=base.bank(cls,17)[1];model=base.MultiMetric(123).cuda()
        torch.manual_seed(101);model.V.data.normal_(std=.01);model.constrain();row=dict(class_name=cls,queries=len(x),bank=len(y),models=6)
        with torch.no_grad():
            q=model(x);b=model(y)
            def ordinary():return torch.cat([(block@b.transpose(1,2)).argmax(-1) for block in q.split(1024,1)],1)
            answers=[]
            for label,fn in [('original',ordinary),('expanded',lambda:expanded_indices(x,y,model))]:
                fn();torch.cuda.synchronize();t=time.time()
                for _ in range(3):idx=fn()
                torch.cuda.synchronize();row[label+'_seconds']=(time.time()-t)/3;answers.append(idx)
            ia,ib=answers;va=(q*torch.gather(b,1,ia[:,:,None].expand(-1,-1,384))).sum(-1);vb=(q*torch.gather(b,1,ib[:,:,None].expand(-1,-1,384))).sum(-1)
            row['index_disagreement']=int((ia!=ib).sum());row['total_queries']=ia.numel();row['selected_distance_max_abs']=float((va-vb).abs().max())
        print(json.dumps(row),flush=True);results.append(row)
        del features,x,y,model,q,b,answers,ia,ib,va,vb;torch.cuda.empty_cache()
    save(base.OUT/'algebra_schedule_benchmark.json',dict(status='DIAGNOSTIC_ONLY_NOT_USED_FOR_TRAINING',rows=results,source_sha256=sha(Path(__file__)),real_GT_decodes=0))
if __name__=='__main__':run()
