"""Read-only attribution of a sealed crop-fusion run. No detector fit or sweep."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def quantile(xs,q):
    a=sorted(xs);j=(len(a)-1)*q;i=int(j)
    return a[i]+(j-i)*(a[min(i+1,len(a)-1)]-a[i])


def diagnose(run,out):
    start=time.monotonic()
    if out.exists():raise FileExistsError(out)
    for seal in ['score_seal.json','evaluation_seal.json']:
        raw=read(run/seal);files=raw['files'] if seal=='score_seal.json' else raw
        for f,h in files.items():assert sha(run/f)==h,(seal,f)
    out.mkdir(parents=True)
    scores=read(run/'scores.json');thresholds=read(run/'thresholds.json')
    evaluation=read(run/'image_evaluation.json');lookup={(r['dataset'],r['image'],r['arm']):r for r in evaluation}
    groups=[];changes=[];identities=[]
    for ck,ts in thresholds.items():
        ds,cls=ck.split('/');rows=[r for r in scores if r['dataset']==ds and r['class_name']==cls]
        cal=[r for r in rows if r['role']=='calibration'];assert len(cal)==20
        normals=[r for r in rows if r['role']=='test' and lookup[ds,r['image'],'AD_official']['label']==0]
        stats={}
        for arm in ts:
            cv=[r['scores'][arm] for r in cal];nv=[r['scores'][arm] for r in normals]
            assert abs(quantile(cv,.95)-ts[arm])<1e-12
            tail=sorted(cal,key=lambda r:r['scores'][arm])[-2:]
            stats[arm]=dict(cal_median=statistics.median(cv),cal_max=max(cv),q95=ts[arm],normal_test_median=statistics.median(nv),normal_test_q95=quantile(nv,.95),normal_test_above_cal_max=sum(s>max(cv) for s in nv),q95_tail=[dict(image=r['image'],score=r['scores'][arm]) for r in tail])
        comparisons={}
        for arm in ['AD_official','W_map_top1','LoFusion_K']:
            new=[];removed=[]
            for r in normals:
                im=r['image'];a=lookup[ds,im,'CropFusion_K'];b=lookup[ds,im,arm]
                if a['pred']==b['pred']:continue
                event='new_fp' if a['pred'] else 'removed_fp'
                delta_score=a['score']-b['score'];delta_threshold=a['threshold']-b['threshold']
                x=dict(dataset=ds,class_name=cls,image=im,comparator=arm,event=event,score_difference=delta_score,threshold_difference=delta_threshold,margin_difference=delta_score-delta_threshold,candidate=a,baseline=b,
                    caution='Same readout controls identify arithmetic contribution; swapping thresholds is not a calibrated detector.')
                changes.append(x);(new if a['pred'] else removed).append(x)
            comparisons[arm]=dict(new_fp=len(new),removed_fp=len(removed),new_fp_candidate_score_not_higher=sum(x['score_difference']<=0 for x in new),
                new_fp_candidate_score_below_comparator_threshold=sum(x['candidate']['score']<=x['baseline']['threshold'] for x in new))
        for r in rows:
            s=r['scores'];gap=.5*(s['W_map_top1']+s['HiCrop_only'])-s['CropFusion_K']
            assert gap>=-1e-10
            identities.append(dict(dataset=ds,class_name=cls,image=r['image'],role=r['role'],alignment_gap=gap,
                detail_score_term=.5*(s['HiCrop_only']-s['W_map_top1']),threshold_term=ts['W_map_top1']-ts['CropFusion_K'],
                margin_shift=(s['CropFusion_K']-ts['CropFusion_K'])-(s['W_map_top1']-ts['W_map_top1'])))
        groups.append(dict(dataset=ds,class_name=cls,normal_count=len(normals),stats=stats,comparisons=comparisons))
    summary=dict(status='COMPLETE_SEALED_SCORE_ATTRIBUTION',groups=groups,
        exact_identity='marginF-marginW = .5*(scoreH-scoreW) - alignment_gap + (thresholdW-thresholdF)',
        limitations=['Calibration/test score differences do not prove physical distribution shift or insufficient reference coverage.','Normal test labels used for diagnosis only; no thresholds, weights, or hyperparameters fitted.','Native official vs rendered scores have a readout confound; W_map_top1 is the readout-matched comparator.'],
        source_seals={p:sha(run/p) for p in ['score_seal.json','evaluation_seal.json']},encoder_calls=0,training_updates=0,gpu_calls=0,elapsed_seconds=time.monotonic()-start)
    for name,data in [('summary.json',summary),('normal_changes.json',changes),('margin_decomposition.json',identities)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'normal_changes':len(changes),'groups':len(groups),'status':summary['status']}))


def coverage_probe(run,out):
    """One cached local token at each fusion peak; descriptive coverage evidence only."""
    import numpy as np
    import faiss
    faiss.omp_set_num_threads(2)
    contract=read(run/'contract.json');ev=read(run/'image_evaluation.json')
    scores=read(run/'scores.json');ix={(r['dataset'],r['image'],r['arm']):r for r in ev}
    def feature(ds,im,angle=0,view='whole'):
        k=hashlib.sha256(f'{ds}|{im}|{angle}|{view}'.encode()).hexdigest()[:24]
        with np.load(run/'features'/f'{k}.npz',allow_pickle=False) as z:return z['features'].copy(),tuple(z['grid'])
    result=[]
    for sc in contract['scope']:
        ds,cls=sc['dataset'],sc['class_name'];normal=[r for r in ev if r['dataset']==ds and r['class_name']==cls and r['arm']=='CropFusion_K' and r['label']==0]
        new=[r for r in normal if r['pred'] and not ix[ds,r['image'],'AD_official']['pred']]
        controls=sorted([r for r in normal if not r['pred'] and not ix[ds,r['image'],'AD_official']['pred']],key=lambda r:r['image'])[:3]
        pools={}
        for name,images,angles in [('reference',sc['reference'],range(0,360,45)),('calibration',sc['calibration'],[0])]:
            arrays=[];meta=[];offset=0
            for im in images:
                for vi in range(4):
                    for angle in angles:
                        f,g=feature(ds,im,angle,f'hi:{vi}');arrays.append(f)
                        meta.append(dict(image=im,crop=vi,angle=angle,grid=list(map(int,g)),start=offset,end=offset+len(f)));offset+=len(f)
            a=np.concatenate(arrays).astype(np.float32);faiss.normalize_L2(a);idx=faiss.IndexFlatL2(a.shape[1]);idx.add(a)
            pools[name]=(idx,meta)
        for r in new+controls:
            im=r['image'];k=hashlib.sha256(f'{ds}|{im}|0|whole'.encode()).hexdigest()[:24]
            # Map shape comes from original-resolution saved arrays, not assumed448.
            with np.load(run/'maps'/f'{k}.npz',allow_pickle=False) as z:h,w=z['CropFusion_K'].shape
            x,y=r['peak_xy'];cw,ch=round(4*w/7),round(4*h/7)
            boxes=[(0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch)]
            available=[(min(x-x0,y-y0,x0+cw-1-x,y0+ch-1-y),vi,x0,y0) for vi,(x0,y0) in enumerate(boxes) if x0<=x<x0+cw and y0<=y<y0+ch]
            _,vi,x0,y0=max(available)
            f,g=feature(ds,im,view=f'hi:{vi}');gy=int(np.clip(round((y-y0+.5)*g[0]/ch-.5),0,g[0]-1));gx=int(np.clip(round((x-x0+.5)*g[1]/cw-.5),0,g[1]-1))
            q=f[gy*g[1]+gx][None,:].copy();faiss.normalize_L2(q)
            row=dict(dataset=ds,class_name=cls,image=im,group='new_fp' if r in new else 'unchanged_tn_control',peak_xy=[x,y],query_crop=vi,query_token_yx=[gy,gx])
            for name,(idx,meta) in pools.items():
                d,j=idx.search(q,1);j=int(j[0,0]);m=next(m for m in meta if m['start']<=j<m['end'])
                row[name]=dict(distance=float(d[0,0]/2),pool_tokens=idx.ntotal,nearest=m,token=j-m['start'])
            result.append(row)
        print('COVERAGE_PROBED',ds,cls,len(new),len(controls),flush=True)
    data=dict(status='DESCRIPTIVE_CACHE_PROBE',rows=result,encoder_calls=0,gpu_calls=0,fit_updates=0,
        caveat='One nearest grid token in the most-interior containing crop, at fused peak. Not exact attribution of bilinear/Gaussian/top1 score. Pools have different token counts; nearer calibration tokens are coverage evidence, not causal proof or a new detection result. Calibration stays out of deployed reference bank.')
    (out/'coverage_probe.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--probe-coverage',action='store_true');a=p.parse_args()
    diagnose(a.run,a.output)
    if a.probe_coverage:coverage_probe(a.run,a.output)
