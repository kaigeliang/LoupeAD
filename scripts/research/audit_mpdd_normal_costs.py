"""Post-outcome complete-matrix normal pixel costs; no new inference or threshold selection."""
import argparse,time
from pathlib import Path
import numpy as np
from mpdd_confirmation import read,write,sha

def main(run):
    start=time.monotonic();m=read(run/'mechanism_result.json');pred=run/'predictions';idx=read(pred/'index.json');seal=read(run/'prediction_seal.json');out=[]
    for r in m['records']:
        c=r['class_name'];s=r['seed'];t=r['thresholds'];specs={}
        for a in [1,4]:
            for b in [1,4]:specs[f'r{a}_t{b}']={a:t[str(b)]}
        for j,v in enumerate(r['loo']):specs[f'loo{j}']={k:v['thresholds'][str(k)] for k in [1,4]}
        counters={name:{str(k):dict(normal_images=0,positive_pixels=0,total_pixels=0,images_with_positive_map=0,gated_positive_pixels=0,image_alerts=0) for k in kk} for name,kk in specs.items()}
        for k in [1,4]:
            rr=[x for x in idx if x['class_name']==c and x['seed']==s and x['k']==k and '/test/good/' in x['image']]
            for x in rr:
                p=pred/x['map'];assert sha(p)==seal['files'][p.name];v=np.sort(np.load(p).ravel());n=len(v)
                for name,kk in specs.items():
                    if k not in kk:continue
                    it,mt=kk[k];npositive=int(n-np.searchsorted(v,mt,side='right'));alert=x['score']>it;z=counters[name][str(k)];z['normal_images']+=1;z['positive_pixels']+=npositive;z['total_pixels']+=n;z['images_with_positive_map']+=int(npositive>0);z['gated_positive_pixels']+=npositive*int(alert);z['image_alerts']+=int(alert)
        for cc in counters.values():
            for z in cc.values():z['normal_pixel_fpr']=z['positive_pixels']/z['total_pixels'];z['gated_normal_pixel_fpr']=z['gated_positive_pixels']/z['total_pixels']
        out.append(dict(class_name=c,seed=s,costs=counters));print('NORMAL_COST',c,s,flush=True)
    write(run/'normal_cost_audit.json',dict(status='COMPLETE',analysis_timing='Post-outcome cost disclosure for all predeclared factorial and leave-one-out cells; not a preregistered predictor or selected threshold policy',code_sha256=sha(__file__),mechanism_result_sha256=sha(run/'mechanism_result.json'),prediction_seal_sha256=sha(run/'prediction_seal.json'),new_forwards=0,records=out,cpu_seconds=time.monotonic()-start))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
