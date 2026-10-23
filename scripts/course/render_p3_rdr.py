"""Fixed-rule post-evaluation illustrations. Per-panel heat scales disclosed."""
import os
os.environ['MPLBACKEND']='Agg';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,matplotlib.pyplot as plt
from research.course.common import read,save,sha,MANIFEST,RUN,key
from research.course.p3_af import stress,CONDITIONS
from scripts.course.run_p3_rdr import OUT,gzread,load_maps
from scripts.course.evaluate_p3_rdr import ground_truth
from scripts.course.diagnose_p3_rdr import detail_maps

def main():
 assert read(OUT/'evaluation_receipt.json')['status']=='COMPLETE'
 rows=gzread(OUT/'scores.json.gz');m=read(MANIFEST);tau=read(OUT/'thresholds.json');fits=read(OUT/'normal_fits.json');samples={s['image']:s for s in m['samples'] if s['role']=='test'}
 folder=OUT/'figures';folder.mkdir(exist_ok=True);selected=[]
 for cls in m['classes']:
  rr=[r for r in rows if r['role']=='test' and r['class_name']==cls]
  def pred(r,a):return r['scores'][a]>tau[cls][str(r['seed'])][a]
  rules=[('rescued FN',lambda r:r['condition']=='clean' and samples[r['image']]['label'] and pred(r,'R6') and not pred(r,'R0')),
         ('lost TP',lambda r:r['condition']=='clean' and samples[r['image']]['label'] and not pred(r,'R6') and pred(r,'R0')),
         ('added FP',lambda r:r['condition']=='clean' and not samples[r['image']]['label'] and pred(r,'R6') and not pred(r,'R0')),
         ('removed FP',lambda r:r['condition']=='clean' and not samples[r['image']]['label'] and not pred(r,'R6') and pred(r,'R0'))]
  fig,axes=plt.subplots(4,8,figsize=(20,13));used=set()
  for row,(reason,rule) in enumerate(rules):
   candidates=[r for r in rr if rule(r) and (r['image'],r['seed']) not in used];matched=bool(candidates)
   if not candidates:candidates=[r for r in rr if r['condition']=='clean' and (r['image'],r['seed']) not in used]
   candidates.sort(key=lambda r:(r['image'],r['seed']));r=candidates[0];used.add((r['image'],r['seed']));selected.append(dict(class_name=cls,image=r['image'],seed=r['seed'],condition=r['condition'],requested_case=reason,matched_case=matched,scores=r['scores'],label=samples[r['image']]['label']))
   rgb=np.load(RUN/'rgb448'/f'{key(r["image"])}.npy');gt=ground_truth(samples[r['image']],'clean')['gt'];fit=fits[cls][str(r['seed'])];maps=load_maps(cls,r['seed'],r['image'],'clean',fit);maps['Detail']=detail_maps(cls,r['seed'],r['image'],fit)['R6']
   axes[row,0].imshow(rgb);axes[row,0].set_title(f"{reason}{'' if matched else ' (fallback)'}\n{Path(r['image']).name} s{r['seed']}",fontsize=8)
   axes[row,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axes[row,1].set_title('GT: '+str(samples[r['image']]['label']),fontsize=8)
   for col,a in enumerate(['R0','R2','R3','R6','R7','Detail'],2):
    lo,hi=np.quantile(maps[a],[.01,.99]);axes[row,col].imshow(maps[a],cmap='inferno',vmin=lo,vmax=max(hi,lo+1e-8))
    if gt.any():axes[row,col].contour(gt,levels=[.5],colors=['cyan'],linewidths=.4)
    title=f"{a} {'NG' if pred(r,a) else 'OK'}\nS={r['scores'][a]:.2f} tau={tau[cls][str(r['seed'])][a]:.2f}" if a!='Detail' else 'R6 detail only'
    axes[row,col].set_title(title,fontsize=8)
   for ax in axes[row]:ax.axis('off')
  fig.suptitle(cls+' | each heatmap uses its own 1-99% scale; intensity NOT comparable; cyan=GT; post-freeze examples',fontsize=11,y=.995);fig.tight_layout(rect=(0,0,1,.96),h_pad=2.8,w_pad=1);fig.savefig(folder/f'{cls}_cases.png',dpi=120);plt.close(fig)
 save(OUT/'selected_cases.json',dict(cases=selected,unique_images=len({r['image'] for r in selected}),selection='first lexicographic image/seed matching each frozen flip type; unavailable type explicitly fallback'))
 macro=read(OUT/'macro.json');fig,axes=plt.subplots(2,2,figsize=(13,8))
 for ax,k,title in zip(axes.ravel(),['image_auroc','recall','fpr','pixel_ap'],['Image AUROC','Recall','False-positive rate','Pixel AP']):
  for a,label,color in zip(['R0','R1','R2','R6','R7'],['AD-P','Old A','Native A','RDR','Shuffled'],['#475569','#ca8a04','#2563eb','#dc2626','#9333ea']):
   ax.errorbar(range(4),[macro[c][a][k]['mean']*100 for c in CONDITIONS],yerr=[macro[c][a][k]['sd']*100 for c in CONDITIONS],marker='o',label=label,color=color,capsize=3,alpha=.85)
  ax.set_xticks(range(4),['Clean','Dim 0.7','Bright 1.3','Shift']);ax.set_title(title);ax.set_ylabel('% (mean +/- seed SD)');ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=150);plt.close(fig)
 save(OUT/'gallery_receipt.json',dict(status='RENDERED_PENDING_VISUAL_REVIEW',source_sha256=sha(Path(__file__)),selected_cases=len(selected),unique_images=len({r['image'] for r in selected}),files=7))
if __name__=='__main__':main()
