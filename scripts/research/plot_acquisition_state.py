"""Post-seal visual audit for the fixed acquisition-state experiment."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from acquisition_state import read,sha,require,select_maps,transform,CONDITIONS,ARMS

def run(protocol,root,out,overview_only=False):
    p=read(protocol);seal=read(root/'prediction_seal.json');require(sha(root/'predictions.json')==seal['predictions_sha256'],'seal')
    require(not out.exists(),'fresh figures');out.mkdir(parents=True)
    if not overview_only:(out/'cards').mkdir()
    summary=list(csv.DictReader((root/'evaluation/by_condition.csv').open()))
    methods=['official','rotation_score_mean','rotation4','shared_trim','union_view_patch']
    fig,axes=plt.subplots(1,2,figsize=(13,4.2))
    for ax,metric in zip(axes,['FP','FN']):
        for method in methods:
            vals=[int(next(r for r in summary if r['class_name']=='pooled' and r['arm']==method and r['condition']==c[0])[metric]) for c in CONDITIONS]
            ax.plot(range(7),vals,marker='o',label=method)
        ax.set_xticks(range(7),[c[0] for c in CONDITIONS],rotation=30,ha='right');ax.set_ylabel(metric+' / 64 sources');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Fixed clean thresholds; 128 historical development sources, seed 0')
    fig.tight_layout();fig.savefig(out/'robustness.png',dpi=160);plt.close(fig)
    if overview_only:return
    records=read(root/'predictions.json');rec={(r['id'],r['condition']):r for r in records}
    changes=read(root/'evaluation/changes.json');cohort=read(Path(p['source_run'])/'cohort.json');meta={r['id']:r for r in cohort['samples']}
    # Every changed query-condition gets a card; no success-only selection.
    cards=[]
    for n,change in enumerate(changes):
        r=rec[change['id'],change['condition']];m=meta[r['id']];hw=r['grid_hw'];h,w=hw[0]*14,hw[1]*14
        path=Path(p['data_root'])/r['id'];require(sha(path)==m['sha256'],'image pin')
        with Image.open(path) as im:
            nh,nw=m['native_hw'];rh=int(448*nh/min(nh,nw));rw=int(448*nw/min(nh,nw))
            clean=np.asarray(im.convert('RGB').resize((rw,rh),Image.Resampling.BICUBIC),np.float32)[:h,:w]/255
        condition=next(c for c in CONDITIONS if c[0]==r['condition']);obs=transform(clean,*condition[1:])
        with np.load(root/r['file']) as z:maps,scores,diag=select_maps(z['views'],z['keep'])
        with np.load(root/'evaluation/masks'/Path(r['file']).name) as z:gt=z['gt_fraction'].reshape(hw);valid=z['valid_fraction'].reshape(hw)
        fig,ax=plt.subplots(1,6,figsize=(17,3.8))
        ax[0].imshow(clean);ax[0].set_title('Clean input')
        ax[1].imshow(obs);ax[1].set_title('Observed '+r['condition'])
        ax[2].imshow(gt,cmap='gray',vmin=0,vmax=1);ax[2].contour(valid<1,levels=[.5],colors='orange',linewidths=.5);ax[2].set_title('GT fraction / invalid border')
        vmax=max(float(maps[0].max()),float(maps[2].max()),float(maps[8].max()),1e-10)
        for a,j in zip(ax[3:],[0,8,2]):
            a.imshow(maps[j],cmap='magma',vmin=0,vmax=vmax)
            if gt.max()>0:a.contour(gt>0,levels=[.5],colors='cyan',linewidths=.7)
            a.set_title(ARMS[j]+'\nscore %.5f'%scores[j])
        for a in ax:a.axis('off')
        title=r['id']+' | '+r['condition']+' | shared state '+str(diag['trim_state'])+' | label '+str(change['label'])+' | alarm '+str(change['alarm'])
        fig.suptitle(title,fontsize=9);fig.tight_layout();fname='cards/%03d.png'%n;fig.savefig(out/fname,dpi=110);plt.close(fig)
        cards.append(dict(file=fname,id=r['id'],condition=r['condition'],label=change['label'],candidate_alarm=change['alarm'],GT_peak=change['peak_GT'],top_any_GT=change['top_any_GT']))
    (out/'cards.json').write_text(json.dumps(cards,indent=2)+'\n')
    print(json.dumps(dict(cards=len(cards),overview=str(out/'robustness.png'))))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--overview-only',action='store_true');a.add_argument('--protocol',type=Path,required=True);a.add_argument('--run',type=Path,required=True);a.add_argument('--out',type=Path,required=True);x=a.parse_args();run(x.protocol,x.run,x.out,x.overview_only)
