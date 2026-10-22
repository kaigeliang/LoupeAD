"""Reconstruct fixed normal-only synthetic examples without encoder calls."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from research.course.common import read,save,key,sha,MANIFEST
from research.course.p3_af import synthetic
from scripts.course.run_p3_af import WORK,OUT,source_rgb

def main():
    m=read(MANIFEST);classes=list(m['classes']);pages=[];cases=[]
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for page,start in enumerate(range(0,6,3),1):
        fig,axes=plt.subplots(3,3,figsize=(11,11))
        for row,cls in enumerate(classes[start:start+3]):
            image=sorted(m['classes'][cls]['references']['17']['4'])[0];rgb=source_rgb(image)
            tag='|'.join(map(str,[image,'clean',448,0,None]))
            with np.load(WORK/'features'/f'{key(tag)}.npz') as z:fg=z['keep']
            axes[row,0].imshow(rgb);axes[row,0].set_title(cls+' normal reference',fontsize=9)
            for col,family in enumerate(['cutpaste','scar'],1):
                a,occ,info=synthetic(rgb,fg,family,0,image)
                axes[row,col].imshow(a);x,y,w,h=info['xywh']
                axes[row,col].add_patch(Rectangle((x,y),w,h,fill=False,color='cyan',linewidth=1))
                axes[row,col].set_title(f'{family}; positive patches={(occ>=.1).sum()}',fontsize=9)
                cases.append(dict(image=image,seed=17,family=family,index=0,**info))
            for ax in axes[row]:ax.axis('off')
        fig.suptitle('Fixed synthetic inputs: same normal source, no real defect masks',fontsize=12)
        fig.tight_layout();p=folder/f'synthetic_{page:02}.png';fig.savefig(p,dpi=130);plt.close(fig)
        pages.append(dict(path=str(p.relative_to(OUT)),sha256=sha(p)))
    save(OUT/'synthetic_visual_receipt.json',dict(status='RENDERED_PENDING_REVIEW',cases=cases,pages=pages,forward_calls=0,real_gt_decodes=0,source_sha256=sha(Path(__file__))))

if __name__=='__main__':main()
