"""Post-freeze detail-only localization and correspondence diagnostics; no tuning."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,csv,gzip
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from scipy.ndimage import map_coordinates
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,render
from research.course.p3_rdr_v1 import zscore
from research.course.metrics import PixelHistogram
from scripts.course.run_p3_rdr import OUT,raw_path,detail_grid,gzread
from scripts.course.evaluate_p3_rdr import ground_truth,update,exact_arrays,csvwrite
ARMS=['R3','R4','R5','R6','R7']
def detail_maps(cls,seed,image,fit):
 with np.load(raw_path(seed,cls,image,'clean')) as z:
  maps={}
  for a in ARMS:
   v,k=detail_grid(z,a,fit);d=zscore(v,fit['branches'][a]);maps[a]=render(np.where(k,d,min(0,float(d[k].min()))))
 return maps

def one(cls,seed):
 cv2.setNumThreads(1);m=read(MANIFEST);fit=read(OUT/'normal_fits.json')[cls][str(seed)];groups=read(OUT/'execution_protocol.json')['normal_groups'][cls]
 samples={s['image']:s for s in m['samples'] if s['class_name']==cls and s['role']=='test'};images=m['classes'][cls]['test'];truth={x:ground_truth(samples[x],'clean') for x in images}
 maxima={a:[] for a in ARMS};limits={a:[np.inf,-np.inf] for a in ARMS};agree=[]
 for x in groups['normal_threshold']:
  maps=detail_maps(cls,seed,x,fit)
  for a in ARMS:maxima[a].append(float(maps[a].max()))
 tau={a:float(sorted(maxima[a])[48]) for a in ARMS}
 for x in images:
  maps=detail_maps(cls,seed,x,fit)
  for a in ARMS:limits[a]=[min(limits[a][0],float(maps[a].min())),max(limits[a][1],float(maps[a].max()))]
  with np.load(raw_path(seed,cls,x,'clean')) as z:
   k=z['keep'].ravel().astype(bool);n=4*8*2304;agree.append(dict(image=x,label=int(samples[x]['label']),token_agreement=float((z['jh'][k]==z['jl'][k]).mean()),source_agreement=float((z['jh'][k]//(n//4)==z['jl'][k]//(n//4)).mean()),kept=int(k.sum())))
 hist={};stats={a:dict(gt_mean=[],background_mean=[],small_hits=0,small_regions=0,large_hits=0,large_regions=0,region_hits=0,visible_regions=0,normal_FP=0,normal_N=0) for a in ARMS}
 for a in ARMS:
  lo,hi=limits[a];pad=1e-6*max(1,abs(lo),abs(hi));limits[a]=[lo-pad,hi+pad];hist[a]={n:PixelHistogram(lo-pad,hi+pad,n) for n in [65536,131072]}
 oracleids=[next(x for x in images if not samples[x]['label']),next(x for x in images if samples[x]['label'] and truth[x]['gt'].any())];oraclemaps=[]
 for x in images:
  maps=detail_maps(cls,seed,x,fit);g=truth[x]
  if x in oracleids:oraclemaps.append((x,maps))
  for a in ARMS:
   d=maps[a];lo,hi=limits[a];update(hist[a],d,g['gt'],g['mass'],g['regions'],lo,hi);st=stats[a]
   if g['gt'].any():st['gt_mean'].append(float(d[g['gt']].mean()))
   st['background_mean'].append(float(d[~g['gt']].mean()))
   if not samples[x]['label']:st['normal_N']+=1;st['normal_FP']+=int(d.max()>tau[a])
   points=map_coordinates(d,g['coords'],order=1,mode='nearest',prefilter=False) if g['ids'].size else np.empty(0)
   hits=np.bincount(g['ids'],weights=points>tau[a],minlength=len(g['areas']))>0;visible=g['retained']>0;visible[0]=False
   small=(g['equivalent']<=196)&visible;large=(g['equivalent']>784)&visible
   st['small_hits']+=int((hits&small).sum());st['small_regions']+=int(small.sum());st['large_hits']+=int((hits&large).sum());st['large_regions']+=int(large.sum());st['region_hits']+=int((hits&visible).sum());st['visible_regions']+=int(visible.sum())
 rows=[]
 for a in ARMS:
  coarse=hist[a][65536].result();fine=hist[a][131072].result();err=max(abs(coarse[k]-fine[k]) for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030'])
  lo,hi=limits[a];sub={65536:PixelHistogram(lo,hi,65536)}
  for x,maps in oraclemaps:g=truth[x];update(sub,maps[a],g['gt'],g['mass'],g['regions'],lo,hi)
  exact=exact_arrays([v[a] for x,v in oraclemaps],[truth[x] for x,v in oraclemaps]);oracleerr=max(abs(sub[65536].result()[k]-exact[k]) for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030'])
  method='65536_checked_131072_and_exact_subset'
  if err>.001 or oracleerr>.001:coarse=exact_arrays([detail_maps(cls,seed,x,fit)[a] for x in images],[truth[x] for x in images]);method='full_exact'
  st=stats[a];st['gt_mean']=float(np.mean(st['gt_mean']));st['background_mean']=float(np.mean(st['background_mean']))
  rows.append(dict(class_name=cls,seed=seed,arm=a,condition='clean',**coarse,**st,pixel_threshold=tau[a],available=fit['branches'][a]['available'],histogram_error=err,exact_subset_error=oracleerr,method=method))
 save(OUT/'diagnostic_parts'/f'{cls}_{seed}.json',dict(rows=rows,correspondence=agree));return cls,seed

def main():
 assert read(OUT/'score_receipt.json')['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION';m=read(MANIFEST)
 jobs=[(c,s) for c in m['classes'] for s in SEEDS if not (OUT/'diagnostic_parts'/f'{c}_{s}.json').exists()]
 with ProcessPoolExecutor(max_workers=3) as pool:
  for f in as_completed([pool.submit(one,*j) for j in jobs]):print(f.result(),flush=True)
 rows=[];agreement=[]
 for cls in m['classes']:
  for seed in SEEDS:
   p=read(OUT/'diagnostic_parts'/f'{cls}_{seed}.json');rows.extend(p['rows']);agreement.extend(dict(class_name=cls,seed=seed,**r) for r in p['correspondence'])
 csvwrite(OUT/'detail_only_clean.csv',rows);csvwrite(OUT/'correspondence_clean.csv',agreement)
 fits=read(OUT/'normal_fits.json');tau=read(OUT/'thresholds.json');records=gzread(OUT/'scores.json.gz');labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'}
 thresholds=[];margins=[]
 for cls in m['classes']:
  for seed in SEEDS:
   fit=fits[cls][str(seed)];t=tau[cls][str(seed)];effective=fit['base']['median']+fit['base']['scale']*t['R6']
   thresholds.append(dict(class_name=cls,seed=seed,old_base_threshold=t['R0'],R6_effective_base_threshold=effective,base_threshold_change=effective-t['R0']))
 for r in records:
  if r['role']!='test':continue
  cls=r['class_name'];seed=r['seed'];fit=fits[cls][str(seed)];t=tau[cls][str(seed)];bz=float(zscore(r['scores']['R0'],fit['base']));dz=float(zscore(r['global_scores']['R6'],fit['branches']['R6']));prediction=r['scores']['R6']>t['R6'];baseline=r['scores']['R0']>t['R0']
  margins.append(dict(class_name=cls,seed=seed,condition=r['condition'],image=r['image'],label=labels[r['image']],base_score=r['scores']['R0'],base_z=bz,detail_z=dz,score=r['scores']['R6'],threshold=t['R6'],margin=r['scores']['R6']-t['R6'],detail_wins=int(fit['branches']['R6']['available'] and dz>bz),prediction=int(prediction),baseline_prediction=int(baseline)))
 csvwrite(OUT/'effective_base_thresholds.csv',thresholds)
 with gzip.open(OUT/'R6_margins.csv.gz','wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(margins[0]));w.writeheader();w.writerows(margins)
 margin_summary={c:{str(y):dict(n=len(vv),detail_wins=sum(r['detail_wins'] for r in vv),mean_margin=float(np.mean([r['margin'] for r in vv]))) for y in [0,1] for vv in [[r for r in margins if r['condition']==c and r['label']==y]]} for c in ['clean','dim_070','bright_130','shift_12_m8']}
 summary={a:{k:float(np.mean([r[k] for r in rows if r['arm']==a])) for k in ['pixel_ap','pixel_auroc','gt_mean','background_mean']} for a in ARMS}
 for a in ARMS:summary[a].update({k:sum(r[k] for r in rows if r['arm']==a) for k in ['small_hits','small_regions','large_hits','large_regions','region_hits','visible_regions','normal_FP','normal_N']})
 save(OUT/'mechanism_diagnostics.json',dict(status='COMPLETE',source_sha256=sha(Path(__file__)),scope='post-freeze clean full-six-class three-seed detail-only maps, no new fitting or arm selection',margin_summary=margin_summary,raised_base_thresholds=sum(r['base_threshold_change']>1e-10 for r in thresholds),summary=summary,disabled_branches=[dict(class_name=c,seed=s,arm=a) for c in fits for s in fits[c] for a in ARMS if not fits[c][s]['branches'][a]['available']],source_fallbacks=sum(sum(fits[c][s]['source'][a]['fallback']) for c in fits for s in fits[c] for a in ['R6','R7']),token_agreement=float(np.mean([r['token_agreement'] for r in agreement])),source_agreement=float(np.mean([r['source_agreement'] for r in agreement])),semantic_color_defect_subgroups='NOT_AVAILABLE: frozen manifest has binary labels and masks only; no post-hoc guessed labels'))
if __name__=='__main__':main()
