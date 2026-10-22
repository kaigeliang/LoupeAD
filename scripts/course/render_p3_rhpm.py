"""Post-freeze fixed-rule diagnostic galleries and metric plots."""
import os
os.environ['MPLBACKEND']='Agg';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
import cv2
from research.course.common import read,save,MANIFEST,RUN,key
from research.course.p3_af import stress,CONDITIONS
from scripts.course.run_p3_rhpm import OUT,gzread,load_maps
from scripts.course.evaluate_p3_rhpm import ground_truth

def main():
 assert read(OUT/'evaluation_receipt.json')['status']=='COMPLETE'
 rows=gzread(OUT/'scores.json.gz');m=read(MANIFEST);tau=read(OUT/'thresholds.json');samples={s['image']:s for s in m['samples'] if s['role']=='test'}
 folder=OUT/'figures';folder.mkdir(exist_ok=True);selected=[]
 for cls in m['classes']:
  rr=[r for r in rows if r['role']=='test' and r['class_name']==cls]
  def pred(r,a):return r['scores'][a]>tau[cls][str(r['seed'])][a]
  rules=[('rescued_FN',lambda r:r['condition']=='clean' and samples[r['image']]['label'] and pred(r,'C3') and not pred(r,'C0')),
         ('lost_TP',lambda r:r['condition']=='clean' and samples[r['image']]['label'] and not pred(r,'C3') and pred(r,'C0')),
         ('bright_added_FP',lambda r:r['condition']=='bright_130' and not samples[r['image']]['label'] and pred(r,'C3') and not pred(r,'C0')),
         ('heldout_vs_shared',lambda r:r['condition']=='bright_130' and pred(r,'C3')!=pred(r,'C2'))]
  fig,axes=plt.subplots(4,6,figsize=(15,11));used=set()
  for row,(reason,rule) in enumerate(rules):
   candidates=[r for r in rr if rule(r) and (r['image'],r['seed'],r['condition']) not in used];matched=bool(candidates)
   if not candidates:candidates=[r for r in rr if r['condition']=='clean' and (r['image'],r['seed'],r['condition']) not in used]
   candidates.sort(key=lambda r:(-abs(r['scores']['C3']-r['scores']['C2']),r['image'],r['seed']))
   r=candidates[0];used.add((r['image'],r['seed'],r['condition']));selected.append(dict(class_name=cls,image=r['image'],seed=r['seed'],condition=r['condition'],requested_case=reason,matched_case=matched,scores=r['scores'],label=samples[r['image']]['label']))
   rgb=stress(np.load(RUN/'rgb448'/f'{key(r["image"])}.npy'),r['condition']);gt=ground_truth(samples[r['image']],r['condition'])['gt'];maps=load_maps(cls,r['seed'],r['image'],r['condition']);hi=max(float(maps[a].max()) for a in ['C0','C2','C3','C7'])
   axes[row,0].imshow(rgb);axes[row,0].set_title(f"{reason}{'' if matched else ' (fallback)'}\n{Path(r['image']).name} s{r['seed']} {r['condition']}",fontsize=8)
   axes[row,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axes[row,1].set_title('GT: '+str(samples[r['image']]['label']),fontsize=8)
   for col,a in enumerate(['C0','C2','C3','C7'],2):
    axes[row,col].imshow(maps[a],cmap='inferno',vmin=0,vmax=hi);axes[row,col].set_title(f"{a} {'NG' if pred(r,a) else 'OK'}\nS={r['scores'][a]:.2f} tau={tau[cls][str(r['seed'])][a]:.2f}",fontsize=8)
   for ax in axes[row]:ax.axis('off')
  fig.suptitle(cls+' | identical heat scale within each row; examples selected after frozen evaluation',fontsize=11);fig.tight_layout();fig.savefig(folder/f'{cls}_cases.png',dpi=120);plt.close(fig)
 save(OUT/'selected_cases.json',dict(cases=selected,unique_images=len({r['image'] for r in selected}),selection='fixed four types per class; unavailable types use largest C3-C2 score difference, explicitly marked fallback'))
 macro=read(OUT/'macro.json');fig,axes=plt.subplots(2,2,figsize=(12,8));colors=['#475569','#0d9488','#dc2626']
 for ax,k,title in zip(axes.ravel(),['image_auroc','recall','fpr','pixel_ap'],['Image AUROC','Recall','False-positive rate','Pixel AP']):
  for a,label,color in zip(['C0','C2','C3'],['AD-P','Shared','RHPM'],colors):
   y=[macro[c][a][k]['mean']*100 for c in CONDITIONS];sd=[macro[c][a][k]['sd']*100 for c in CONDITIONS]
   ax.errorbar(range(4),y,yerr=sd,marker='o',label=label,color=color,capsize=3)
  ax.set_xticks(range(4),['Clean','Dim 0.7','Bright 1.3','Shift']);ax.set_title(title);ax.set_ylabel('% (mean +/- seed SD)');ax.grid(alpha=.2)
 axes[0,0].legend();fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=150);plt.close(fig)
 save(OUT/'gallery_receipt.json',dict(status='RENDERED_PENDING_VISUAL_REVIEW',selected_cases=len(selected),unique_images=len({r['image'] for r in selected}),files=7))
if __name__=='__main__':main()
