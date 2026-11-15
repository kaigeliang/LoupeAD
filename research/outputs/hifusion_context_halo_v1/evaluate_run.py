#!/usr/bin/env python3
"""Evaluate only after score seal; all thresholds are fixed by normal calibration."""
from common import *
import time
import evaluate as ev

def main():
 start=time.monotonic();p=check_binding();seal=read(ROOT/'score_seal.json');assert seal['status']=='SEALED' and seal['protocol_sha256']==sha(ROOT/'protocol.json')
 for f,h in seal['files'].items():assert sha(ROOT/f)==h,f
 for f,h in p['evaluation_hashes'].items():assert sha(SOURCE/f)==h,f
 gtindex=read(SOURCE/'evaluation/index.json');lookup={(r['class_name'],r['image'],r['condition']):i for i,r in enumerate(gtindex)}
 masks=np.load(SOURCE/'evaluation/masks.npz')['masks'];cells=[]
 names=('Whole','HiFusion','LoFusion')+ARMS
 for cls in CLASSES:
  data=read(ROOT/cls/'index.json');idx=data['rows'];selected=data['source_indices'];grids=np.load(ROOT/cls/'grids.npy',mmap_mode='r');keeps=np.load(ROOT/cls/'keep.npy');sizes=np.load(ROOT/cls/'sizes.npy');new=read(ROOT/cls/'scores.json')
  ti=[j for j,r in enumerate(idx) if r['group']=='normal_threshold']
  for si,seed in enumerate(SEEDS):
   d=SOURCE/'groups'/f'{cls}_s{seed}';base=np.load(d/'rawmaps.npy',mmap_mode='r');op=read(d/'parameters.json');old=read(d/'scores.json')
   for j,k in enumerate(selected):assert (old[k]['image'],old[k]['condition'])==(idx[j]['image'],idx[j]['condition'])
   def maps(j):
    raw=base[selected[j]];sc=op['scales'];out={'Whole':raw[0],'HiFusion':fused(raw[0],raw[1],sc),'LoFusion':(.5*raw[0]/sc['W']['iqr']+.5*raw[2]/sc['L']['iqr']).astype(np.float32)}
    for a in ARMS:out[a]=fused(raw[0],stitch(grids[si,j],sizes[j],keeps[j],a==ARMS[1]),new[str(seed)][a]['scales'])
    return out
   vals={a:np.asarray(new[str(seed)][a]['scores']) for a in ARMS};taus={a:new[str(seed)][a]['threshold'] for a in ARMS}
   for a,k in [('Whole','W_same_readout'),('HiFusion','HiFusion'),('LoFusion','LoFusion')]:vals[a]=np.array([old[j]['scores'][k] for j in selected]);taus[a]=op['arms'][k]['threshold']
   # Reconstruct unchanged baseline readout on fit normals as an arithmetic parity check.
   for j in (0,1):assert abs(score(maps(j)['HiFusion'],op['arms']['HiFusion'])-vals['HiFusion'][j])<2e-4
   calmax={a:[] for a in names}
   for j in ti:
    for a,m in maps(j).items():calmax[a].append(float(m.max()))
   pt={a:sorted(v)[48] for a,v in calmax.items()}
   for cond in CONDS:
    inds=[j for j,r in enumerate(idx) if r['group']=='test' and r['condition']==cond];gi=[lookup[(cls,idx[j]['image'],cond)] for j in inds];y=np.array([gtindex[i]['label'] for i in gi],bool);gts=masks[gi].astype(bool)
    res={};maximum={a:0. for a in names}
    for j in inds:
     for a,m in maps(j).items():maximum[a]=max(maximum[a],float(m.max()))
    hists={a:{mode:[ev.PixelHistogram(0.,maximum[a],b) for b in (65536,131072)] for mode in ('independent','image_gated')} for a in names}
    diag={a:{'edge_pixels_hit':0,'edge_pixels_total':0,'small_pixels_hit':0,'small_pixels_total':0,'small_regions_hit':0,'small_regions_total':0,'normal_fp_pixels':0,'normal_pixels':0} for a in names}
    for loc,(j,g) in enumerate(zip(inds,gts)):
     cc,num,areas,rw=ev.components(g);edge=np.zeros_like(g);edge[:14]=True;edge[-14:]=True;edge[:,:14]=True;edge[:,-14:]=True;edge&=g
     smallids=np.flatnonzero((areas<=2007)&(np.arange(len(areas))>0));small=np.isin(cc,smallids)&g
     for a,m in maps(j).items():
      alarm=bool(vals[a][j]>taus[a]);gated=m if alarm else np.zeros_like(m)
      for h in hists[a]['independent']:h.add(m,g,rw,num)
      for h in hists[a]['image_gated']:h.add(gated,g,rw,num)
      pred=m>pt[a];z=diag[a];z['edge_pixels_hit']+=int((pred&edge).sum());z['edge_pixels_total']+=int(edge.sum());z['small_pixels_hit']+=int((pred&small).sum());z['small_pixels_total']+=int(small.sum());z['small_regions_total']+=len(smallids);z['small_regions_hit']+=sum(bool((pred&(cc==k)).any()) for k in smallids)
      if not y[loc]:z['normal_fp_pixels']+=int(pred.sum());z['normal_pixels']+=g.size
    for a in names:
     v=vals[a][inds];pred=v>taus[a];orig=vals['HiFusion'][inds]>taus['HiFusion'];image=ev.detection_metrics(y,v,taus[a]);pixels={}
     for mode,hs in hists[a].items():
      lo,hi=[h.result() for h in hs];delta=max(abs(lo[k]-hi[k]) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030'));assert delta<.001,('HISTOGRAM',cls,seed,cond,a,mode,delta);pixels[mode]={**hi,'two_bin_max_delta':delta}
     trans={'new_fp':int((pred&~orig&~y).sum()),'removed_fp':int((~pred&orig&~y).sum()),'gained_tp':int((pred&~orig&y).sum()),'lost_tp':int((~pred&orig&y).sum())}
     res[a]={'image':image,'pixels':pixels,'transitions_vs_HiFusion':trans,'diagnostics':diag[a],'pixel_threshold':pt[a]}
    cells.append({'class':cls,'seed':seed,'condition':cond,'arms':res});save(ROOT/'evaluation_progress.json',{'cells_done':len(cells),'last':[cls,seed,cond],'elapsed':time.monotonic()-start});print('EVAL',cls,seed,cond,flush=True)
 summary={}
 for cond in CONDS:
  subset=[c for c in cells if c['condition']==cond];summary[cond]={}
  for a in names:
   summary[cond][a]={'image':{k:float(np.mean([c['arms'][a]['image'][k] for c in subset])) for k in ('auroc','ap','fpr','recall')},'pixels':{mode:{k:float(np.mean([c['arms'][a]['pixels'][mode][k] for c in subset])) for k in ('pixel_ap','aupro_005')} for mode in ('independent','image_gated')},'transitions':{k:sum(c['arms'][a]['transitions_vs_HiFusion'][k] for c in subset) for k in ('new_fp','removed_fp','gained_tp','lost_tp')}}
 gates={}
 for a in ARMS:
  failures=[]
  for cond in CONDS:
   for cls in (None,)+CLASSES:
    cs=[c for c in cells if c['condition']==cond and (cls is None or c['class']==cls)]
    for metric,sign in [('fpr',1),('recall',-1)]:
     delta=float(np.mean([c['arms'][a]['image'][metric]-c['arms']['HiFusion']['image'][metric] for c in cs]))
     if sign*delta>1e-9:failures.append({'scope':cls or 'macro','condition':cond,'metric':metric,'delta':delta})
   for mode in ('independent','image_gated'):
    for k in ('pixel_ap','aupro_005'):
     delta=summary[cond][a]['pixels'][mode][k]-summary[cond]['HiFusion']['pixels'][mode][k]
     if delta < -0.001:failures.append({'condition':cond,'metric':mode+'_'+k,'delta':delta})
     elif abs(delta)<=0.001:failures.append({'condition':cond,'metric':mode+'_'+k,'delta':delta,'status':'INCONCLUSIVE_NUMERICAL'})
  if summary['shift_12_m8'][a]['image']['fpr']>=summary['shift_12_m8']['HiFusion']['image']['fpr']-1e-9:failures.append({'metric':'shift_fpr_not_strictly_lower'})
  gates[a]={'status':'PASS_DEVELOPMENT_ONLY' if not failures else 'NO_GO_OR_INCONCLUSIVE','failures':failures}
 save(ROOT/'results.json',{'summary':summary,'cells':cells,'gates':gates,'scope':'historical exposed development; three classes; seeds repeat the same images; no independent confirmation','elapsed_seconds':time.monotonic()-start,'score_seal_sha256':sha(ROOT/'score_seal.json')})
 print(json.dumps({'summary':summary,'gates':gates}),flush=True)
if __name__=='__main__':main()
