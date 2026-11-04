"""Contact sheets for every official-vs-fusion changed decision; display scaling only."""
import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import read,save,key
from evaluate import data_path


def main(out,parent):
    changes=[r for r in read(out/'paired_changes.json') if r['comparator']=='AD_official']
    evaluation={(r['dataset'],r['image'],r['arm']):r for r in read(out/'image_evaluation.json')}
    manifest=read(parent/'selection_manifest.json');folder=out/'visual';folder.mkdir(exist_ok=False)
    records=[]
    ordered=sorted(changes,key=lambda r:(r['event'],r['support'],r['dataset'],r['image']))
    for start in range(0,len(ordered),4):
        rows=ordered[start:start+4];fig,axes=plt.subplots(len(rows),3,figsize=(12,len(rows)*3.5),squeeze=False)
        for i,r in enumerate(rows):
            ds,cls,im=r['dataset'],r['class_name'],r['image'];asset=manifest['datasets'][ds]['classes'][cls]['expected_assets'][im]
            rgb=cv2.cvtColor(cv2.imread(str(data_path(ds,im))),cv2.COLOR_BGR2RGB)
            gt=cv2.imread(str(data_path(ds,asset['mask'])),0)>0 if asset['label'] else np.zeros(rgb.shape[:2],bool)
            axes[i,0].imshow(rgb)
            if gt.any():axes[i,0].contour(gt,levels=[.5],colors=['lime'],linewidths=.6)
            axes[i,0].set_title(f"{ds}/{cls} {Path(im).parent.name}/{Path(im).name}\n{r['event']} | {r['support']}",fontsize=9)
            with np.load(out/'maps'/f'{key(ds,im)}.npz') as z:
                vmax=max(z['AD_official'].max(),z['CropFusion_K'].max())
                for j,arm in enumerate(['AD_official','CropFusion_K'],1):
                    m=z[arm];e=evaluation[ds,im,arm];axes[i,j].imshow(m,vmin=0,vmax=vmax,cmap='inferno')
                    if gt.any():axes[i,j].contour(gt,levels=[.5],colors=['lime'],linewidths=.6)
                    x,y=e['peak_xy'];axes[i,j].plot(x,y,'c+',markersize=8)
                    axes[i,j].set_title(f"{arm} {e['score']:.4f} / q95 {e['threshold']:.4f}\npeakGT={e['peak_in_gt']}, top1GT={e['top1_gt_fraction']:.3f}",fontsize=9)
            for ax in axes[i]:ax.axis('off')
            records.append(dict(**r,page=f'page_{start//4+1:03d}.jpg',row=i+1))
        fig.tight_layout();fig.savefig(folder/f'page_{start//4+1:03d}.jpg',dpi=115);plt.close(fig)
    save(folder/'index.json',records)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--parent',type=Path,default=Path(__file__).resolve().parents[2]/'research/course/crop_fusion_v2');a=p.parse_args();main(a.output,a.parent)
