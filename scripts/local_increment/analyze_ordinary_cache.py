"""Read-only ordinary-top diagnostics; no encoder, fitting, or threshold search.

Replays sealed scores and examines three named counterfactuals at the original
work point. They are post-hoc cache diagnostics, not validated new methods.
"""
import argparse, csv, gzip, hashlib, json, time
from collections import Counter
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    with Path(p).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def top(x):
    k=max(1, int(len(x)*.01))
    return float(np.sort(x)[-k:].mean())


def main(root, out, render):
    start=time.monotonic();out.mkdir(parents=True, exist_ok=False);bound={}
    def bind(f, expected=None):
        h=sha(f)
        assert expected is None or h==expected, str(f)
        bound[str(f)]=h
        return h
    p=read(root/'protocol.json');run=root/'attempt01';seal=read(run/'prediction_seal.json')
    assert seal['status']=='SEALED_PRE_GT' and seal['updates']==0
    bind(root/'protocol.json', seal['protocol_sha256']);bind(run/'prediction_seal.json')
    for f,h in seal['files'].items():bind(run/f,h)
    er=read(run/'evaluation/receipt.json');bind(run/'evaluation/receipt.json')
    for f,h in er['outputs'].items():bind(run/'evaluation'/f,h)
    records=read(run/'predictions.json');tau=read(run/'thresholds.json');arms=p['arms']
    oi=arms.index('ordinary_top');bi=arms.index('official')
    raw=list(csv.DictReader(gzip.open(run/'evaluation/per_image.csv.gz','rt')))
    csvrows={(r['id'],r['condition'],r['arm']):r for r in raw}
    old=Path(p['acquisition']);oldreceipt=read(old/'evaluation/receipt.json')
    bind(old/'evaluation/receipt.json',p['acquisition_sha256']['evaluation/receipt.json'])
    bind(old/'predictions.json',p['acquisition_sha256']['predictions.json'])
    oldrows={(r['id'],r['condition']):r for r in read(old/'predictions.json')}
    calmax={c:max(r['scores'][oi] for r in records if r['role']=='cal' and r['class_name']==c) for c in p['classes']}
    rows=[];cal=[];maps_for_render={};maxerr=0.
    for r in records:
        bind(run/r['file'],r['sha256'])
        with np.load(run/r['file']) as z:
            m=z['maps'][oi].copy();b=z['maps'][bi].copy();hw=tuple(z['grid_hw']);keep=z['keep'].copy()
        for j,x in ((oi,m),(bi,b)):
            e=abs(top(x)-r['scores'][j]);maxerr=max(maxerr,e);assert e<1e-12
        threshold=tau[r['class_name']]['ordinary_top'];k=max(1,int(len(m)*.01));idx=np.argsort(-m,kind='stable')[:k]
        score=top(m);official=top(b)>tau[r['class_name']]['official'];alarm=score>threshold
        if r['role']=='cal':
            cal.append(dict(id=r['id'],class_name=r['class_name'],score=score,threshold=threshold));continue
        cr=csvrows[r['id'],r['condition'],'ordinary_top'];br=csvrows[r['id'],r['condition'],'official']
        assert alarm==(cr['alarm']=='True') and official==(br['alarm']=='True')
        f='masks/'+Path(oldrows[r['id'],r['condition']]['file']).name
        bind(old/'evaluation'/f,oldreceipt['outputs'][f])
        with np.load(old/'evaluation'/f) as z:gt=z['gt_fraction'].copy();valid=z['valid_fraction'].copy()
        assert bool((gt[idx]>0).any())==(cr['support_GT']=='True')
        assert bool((valid[idx]<1).any())==(cr['any_incomplete_support']=='True')
        yy,xx=np.indices(hw);edge=((yy==0)|(xx==0)|(yy==hw[0]-1)|(xx==hw[1]-1)).ravel()
        y=int(cr['label']);clean=csvrows[r['id'],'clean','ordinary_top']
        d=dict(id=r['id'],class_name=r['class_name'],condition=r['condition'],label=y,
            score=score,threshold=threshold,margin_ratio=score/threshold-1,
            official_score=top(b),official_threshold=tau[r['class_name']]['official'],
            alarm=alarm,official_alarm=official,clean_alarm=clean['alarm']=='True',
            new_FP_vs_official=bool(not y and alarm and not official),
            removed_FP_vs_official=bool(not y and not alarm and official),
            rescued_FN=bool(y and alarm and not official),new_FN=bool(y and not alarm and official),
            GT_support=bool((gt[idx]>0).any()),valid_GT_support=bool(((gt[idx]>0)&(valid[idx]==1)).any()),
            top_k=k,top_indices=idx.tolist(),top_values=m[idx].tolist(),
            top_GT_fractions=gt[idx].tolist(),top_valid_fractions=valid[idx].tolist(),
            invalid_top_count=int((valid[idx]<1).sum()),image_edge_top_count=int(edge[idx].sum()),
            peak_edge=bool(edge[idx[0]]),peak_incomplete=bool(valid[idx[0]]<1),
            peak_to_mean=float(m[idx[0]]/score),top1_mass=float(m[idx[0]]/m[idx].sum()),
            effective_top_cells=float(m[idx].sum()**2/(m[idx]**2).sum()),
            grid_hw=[int(x) for x in hw],keep_count=int(keep.sum()))
        for name,drop in [('zero_incomplete',valid<1),('zero_image_edge',edge)]:
            v=m.copy();v[drop]=0;ii=np.argsort(-v,kind='stable')[:k];sc=top(v)
            d[name+'_score']=sc;d[name+'_alarm']=bool(sc>threshold)
            d[name+'_GT_support']=bool((gt[ii]>0).any())
            d[name+'_drop_ratio']=(score-sc)/threshold
        d['cal_max20_alarm']=bool(score>calmax[r['class_name']])
        rows.append(d)
        if not y and (alarm or official):maps_for_render[r['id'],r['condition']]=(m,b,hw,gt,valid,idx)
    assert len(rows)==896 and len(cal)==40
    comparisons=[]
    for condition in ['clean','dim','bright','rotate_plus','rotate_minus','blur','combined','nonclean']:
        rs=[r for r in rows if r['condition']!='clean'] if condition=='nonclean' else [r for r in rows if r['condition']==condition]
        for arm in ['official','ordinary_top','zero_incomplete','zero_image_edge','cal_max20']:
            key='official_alarm' if arm=='official' else 'alarm' if arm=='ordinary_top' else arm+'_alarm'
            comparisons.append(dict(condition=condition,arm=arm,normal=sum(not r['label'] for r in rs),anomaly=sum(r['label'] for r in rs),
                FP=sum(not r['label'] and r[key] for r in rs),FN=sum(r['label'] and not r[key] for r in rs),
                removed_ordinary_FP=sum(not r['label'] and r['alarm'] and not r[key] for r in rs),
                lost_ordinary_TP=sum(r['label'] and r['alarm'] and not r[key] for r in rs),
                kept_rescues=sum(r['rescued_FN'] and r[key] for r in rs),
                lost_rescues=sum(r['rescued_FN'] and not r[key] for r in rs)))
    newfp=[r for r in rows if r['new_FP_vs_official']];rescues=[r for r in rows if r['rescued_FN']]
    quantiles={}
    for name,rs in [('new_FP_shift',[r for r in newfp if r['condition']!='clean']),('rescues_shift',[r for r in rescues if r['condition']!='clean'])]:
        quantiles[name]={key:np.quantile([r[key] for r in rs],[0,.25,.5,.75,1]).tolist() for key in ('margin_ratio','peak_to_mean','effective_top_cells','invalid_top_count','image_edge_top_count')}
    summary=dict(status='COMPLETE_CPU_CACHE_DIAGNOSTIC',source='A direct self-check; not independent B audit',
        scope='All896 query observations +40 clean cal; historically exposed; no model, training or threshold optimization',
        counterfactual_caveat='Keep original top-k and q95 threshold; zeroing is a diagnostic on cached maps. max20 threshold uses same20 normalcal only. None changes sealed outputs or establishes a deployable method.',
        max_score_replay_error=maxerr,calmax=calmax,comparisons=comparisons,
        newFP_by_source_shift=dict(Counter(r['id'] for r in newfp if r['condition']!='clean')),
        newFP_by_condition=dict(Counter(r['condition'] for r in newfp)),
        transitions={scope:dict(rescued_FN=sum(r['rescued_FN'] for r in rs),new_FN=sum(r['new_FN'] for r in rs),new_FP=sum(r['new_FP_vs_official'] for r in rs),removed_FP=sum(r['removed_FP_vs_official'] for r in rs),GT_supported_rescues=sum(r['rescued_FN'] and r['GT_support'] for r in rs)) for scope,rs in [('clean',[r for r in rows if r['condition']=='clean']),('nonclean',[r for r in rows if r['condition']!='clean'])]},
        distribution_quantiles_min_q25_median_q75_max=quantiles)
    save(out/'rows.json',rows);save(out/'calibration.json',cal);save(out/'summary.json',summary)
    if render:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        import cv2
        vr=out/'visuals';vr.mkdir();manifest=[]
        data=Path(p['data_root']);conditions={'clean':(1,0,0),'dim':(1.18,0,0),'bright':(.85,0,0),'rotate_plus':(1,0,12),'rotate_minus':(1,0,-12),'blur':(1,1,0),'combined':(1.18,1,12)}
        selected=sorted([r for r in rows if (r['id'],r['condition']) in maps_for_render],key=lambda r:(not r['new_FP_vs_official'],r['id'],r['condition']))
        for startidx in range(0,len(selected),3):
            chunk=selected[startidx:startidx+3];fig,axes=plt.subplots(len(chunk),4,figsize=(16,3.7*len(chunk)),squeeze=False)
            for rownum,r in enumerate(chunk):
                key=r['id'],r['condition'];m,b,hw,gt,valid,idx=maps_for_render[key];h,w=hw[0]*14,hw[1]*14
                bind(data/r['id'],seal['bindings'][str(data/r['id'])])
                with Image.open(data/r['id']) as im:
                    im=im.convert('RGB');scale=448/min(im.size);im=im.resize((int(im.width*scale),int(im.height*scale)),Image.Resampling.BICUBIC)
                    rgb=np.asarray(im,dtype=np.float32)[:h,:w]/255
                g,blur,angle=conditions[r['condition']];rgb=np.power(rgb,g).astype(np.float32)
                if blur:rgb=cv2.GaussianBlur(rgb,(0,0),blur,borderType=cv2.BORDER_REFLECT_101)
                if angle:rgb=cv2.warpAffine(rgb,cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                axes[rownum,0].imshow(rgb);axes[rownum,0].set_title(r['id'].split('/Data/')[0]+'/'+Path(r['id']).name+' '+r['condition']+' newFP='+str(r['new_FP_vs_official']),fontsize=9)
                for j,(name,arr,t) in enumerate([('official',b,r['official_threshold']),('ordinary_top',m,r['threshold'])],1):
                    ax=axes[rownum,j];ax.imshow(rgb,alpha=.5);ax.imshow(arr.reshape(hw)/t,cmap='inferno',vmin=0,vmax=2,alpha=.72,extent=(0,w,h,0),interpolation='nearest')
                    ii=np.argsort(-arr,kind='stable')[:r['top_k']];ys,xs=np.unravel_index(ii,hw);ax.scatter((xs+.5)*14,(ys+.5)*14,s=12,facecolors='none',edgecolors='lime',linewidths=.7)
                    if (valid<1).any():ax.contour((valid<1).reshape(hw),levels=[.5],colors=['cyan'],linewidths=.6,extent=(0,w,h,0))
                    ax.set_title(name+' score/tau='+str(round(top(arr)/t,4)),fontsize=9)
                ax=axes[rownum,3];ax.plot(np.arange(1,len(idx)+1),np.sort(b)[-len(idx):][::-1]/r['official_threshold'],'o-',label='official');ax.plot(np.arange(1,len(idx)+1),m[idx]/r['threshold'],'s-',label='ordinary');ax.axhline(1,color='gray',linestyle='--');ax.legend(fontsize=7);ax.set_title('Sorted scores; positions may differ',fontsize=8)
                for ax in axes[rownum,:3]:ax.axis('off')
                manifest.append(dict(id=r['id'],condition=r['condition'],newFP=r['new_FP_vs_official'],page=startidx//3,row=rownum))
            fig.suptitle('All normal alert cases. GREEN=top1% cells; CYAN=incomplete view. RGB rendering illustrative.',fontsize=10);fig.tight_layout();fig.savefig(vr/f'page_{startidx//3:03d}.jpg',dpi=100);plt.close(fig)
        save(vr/'manifest.json',manifest)
        (vr/'index.html').write_text('<meta charset="utf-8"><h1>Ordinary top normal alerts</h1>'+''.join(f'<img width="1600" src="{f.name}"><br>' for f in sorted(vr.glob('page_*.jpg'))))
    for f,h in bound.items():assert sha(f)==h,'changed '+f
    save(out/'receipt.json',dict(status='PASS',script_sha256=sha(__file__),model_forwards=0,training_updates=0,GPU_calls=0,new_GT_decodes=0,
        source_RGB_for_illustration=bool(render),input_files=len(bound),input_hashes=bound,seconds=time.monotonic()-start,
        outputs={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--render',action='store_true');args=a.parse_args();main(args.root,args.output,args.render)
