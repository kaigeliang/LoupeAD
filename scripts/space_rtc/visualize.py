"""Post-seal changed-case contact sheets. Displays every no-GT rescue separately."""
import argparse
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--control',choices=['space','same_aug','aug_kd'])
    args=p.parse_args()
    root=Path(args.run)
    dest=root/'evaluation'/('visuals_'+args.control if args.control else 'visuals');dest.mkdir(exist_ok=False)
    sys.path.insert(0,str(root/'source'))
    from run import rgb,perturb,sha
    from evaluate import transformed_gt
    seal=json.loads((root/'prediction_seal.json').read_text())
    assert seal['status']=='SEALED_PRE_GT'
    assert json.loads((root/'evaluation'/'summary.json').read_text())['status']=='COMPLETE'
    contract=json.loads((root/'contract.json').read_text());data=Path(contract['data'])
    manifest=json.loads((root/'manifest.json').read_text());samples={r['id']:r for r in manifest['samples']}
    changes=json.loads((root/'evaluation'/'changes.json').read_text())
    if args.control:changes=[r for r in changes if r['control']==args.control]
    # Complete no-GT rescue set, plus bounded deterministic examples of every flip kind.
    selected=[r for r in changes if r.get('support')=='NO_GT_SUPPORT']
    for kind in ['new_FN','new_FP','removed_FP','rescue']:
        group=sorted([r for r in changes if r['kind']==kind and r not in selected],
                     key=lambda r:(r['control'],r['id'],r['condition']))
        selected.extend(group[:4])
    written=[]
    for page in range(0,len(selected),4):
        chunk=selected[page:page+4]
        fig,axes=plt.subplots(len(chunk),3,figsize=(11,3.2*len(chunk)),squeeze=False,constrained_layout=True)
        for row,(record,axs) in enumerate(zip(chunk,axes)):
            sample=samples[record['id']]
            assert sha(data/sample['image'])==sample['sha256']
            x=perturb(rgb(data/sample['image']),record['condition'])
            gt=None
            if sample['mask']:
                assert sha(data/sample['mask'])==sample['mask_sha256']
                gt,_=transformed_gt(data,sample,record['condition'])
            axs[0].imshow(x)
            if gt is not None and gt.any():axs[0].contour(gt,levels=[.5],colors=['#ff3040'],linewidths=.7)
            short=record['id'].replace('/Data/Images/','/')
            axs[0].set_title(short+' | '+record['condition']+'\n'+record['kind']+' '+record.get('support',''),fontsize=8)
            maps=[]
            for name in ['control','rtc']:
                rel=record[name+'_map'];assert sha(root/rel)==seal['files'][rel]
                maps.append(np.load(root/rel)['maps'].mean(0))
            scale=max(float(m.max()) for m in maps)
            for ax,name,m in zip(axs[1:],['control','rtc'],maps):
                ax.imshow(x);ax.imshow(m,cmap='inferno',alpha=.65,vmin=0,vmax=max(scale,1e-8))
                if gt is not None and gt.any():ax.contour(gt,levels=[.5],colors=['#00ffff'],linewidths=.7)
                y,z=np.unravel_index(m.argmax(),m.shape);ax.plot(z,y,'+',color='white',markersize=9)
                method=record['control'] if name=='control' else 'rtc'
                ax.set_title(f"{method}: {record[name+'_score']:.4f} / tau {record[name+'_threshold']:.4f}",fontsize=9)
            for ax in axs:ax.axis('off')
            written.append(record)
        fig.savefig(dest/f'cases_{page//4+1:02d}.png',dpi=150);plt.close(fig)
    (dest/'selection.json').write_text(json.dumps({'status':'RENDERED_NOT_VISUALLY_REVIEWED',
        'selection':'all NO_GT_SUPPORT rescues plus first four sorted other changes per kind',
        'control_filter':args.control,
        'cases':written,'semantic_background_labels':[],
        'display':'Negative map values clipped at0 for color only; shared control/RTC vmax per row. Scores remain unchanged.'},indent=2)+'\n')
    print(json.dumps({'pages':(len(selected)+3)//4,'cases':len(selected),'all_no_GT_rescues':sum(r.get('support')=='NO_GT_SUPPORT' for r in changes)}))


if __name__=='__main__':main()
