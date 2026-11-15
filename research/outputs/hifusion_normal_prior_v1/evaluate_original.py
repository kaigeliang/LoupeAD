#!/usr/bin/env python3
"""Original-six, four-condition evaluation after candidate scores sealed."""
import csv,hashlib,json,pathlib,sys,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent;SOURCE=pathlib.Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');sys.path.insert(0,str(SOURCE));import evaluate as ev
CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum');SEEDS=(17,29,43);CONDS=('clean','dim_070','bright_130','shift_12_m8')
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def rawmap(a,scale):return (.5*a[0]/scale['W']['iqr']+.5*a[1]/scale['H']['iqr']).astype(np.float32)
def main():
 start=time.monotonic();p=read(ROOT/'original_six_plan.json');ep=read(ROOT/'original_evaluation_plan.json');seal=read(ROOT/'original_scores_seal.json');assert sha(ROOT/'evaluate_original.py')==ep['evaluator_sha256'] and sha(ROOT/'original_six_plan.json')==seal['plan_sha256']==ep['original_six_plan_sha256'] and sha(ROOT/'original_scores_sealed.json')==seal['scores_sha256']
 for name,h in ep['test_sources'].items():assert sha(SOURCE/name)==h,name
 scores=read(ROOT/'original_scores_sealed.json');index=read(SOURCE/'evaluation/index.json');ilook={(z['class_name'],z['image'],z['condition']):i for i,z in enumerate(index)};assert len(ilook)==len(index)==3840
 masks=np.load(SOURCE/'evaluation/masks.npz')['masks'];assert masks.shape==(3840,448,448)
 with (SOURCE/'evaluation/results/pixel_metrics.csv').open(newline='') as f:pixel=list(csv.DictReader(f))
 with (SOURCE/'evaluation/results/image_metrics.csv').open(newline='') as f:image=list(csv.DictReader(f))
 basepix={(z['class_name'],int(z['seed']),z['condition'],z['arm']):z for z in pixel};baseimg={(z['class_name'],int(z['seed']),z['condition'],z['arm']):z for z in image};cells=[]
 for cls in CLASSES:
  for seed in SEEDS:
   t=time.monotonic();data=scores[cls][str(seed)];raw=np.load(SOURCE/'groups'/f'{cls}_s{seed}'/'rawmaps.npy',mmap_mode='r');params=read(SOURCE/'groups'/f'{cls}_s{seed}'/'parameters.json');scale=params['scales'];fitmaps=np.stack([rawmap(raw[i],scale) for i in range(50)]);template=np.quantile(fitmaps,.9,axis=0,method='linear').astype(np.float32);assert hashlib.sha256(template.tobytes()).hexdigest()==data['template_sha256'];candidates=np.asarray(data['candidate_scores']);orig=np.asarray(data['old_scores']);whole=np.asarray(data['whole_scores']);idx=data['index'];assert len(idx)==len(candidates)==len(orig)==len(whole)
   for cond in CONDS:
    inds=[i for i,z in enumerate(idx) if z['group']=='test' and z['condition']==cond];gi=[ilook[(cls,idx[i]['image'],cond)] for i in inds];y=np.array([index[i]['label'] for i in gi],bool);gt=masks[gi].astype(bool);assert y.any() and (~y).any() and len(y)==len(inds)
    arms={'candidate':candidates[inds],'HiFusion':orig[inds],'Whole':whole[inds]};thresholds={'candidate':data['candidate_threshold'],'HiFusion':data['old_threshold'],'Whole':data['whole_threshold']};res={}
    for arm,vals in arms.items():
     neg=np.sort(vals[~y])[::-1];cut=(neg[4]+neg[5])/2;res[arm]={'normal_cal':ev.detection_metrics(y,vals,thresholds[arm]),'fixed_test_5fp':ev.detection_metrics(y,vals,cut),'fixed_test_boundary_tie':bool(neg[4]==neg[5])}
    h=arms['HiFusion']>thresholds['HiFusion'];v=arms['candidate']>thresholds['candidate'];trans={'gained_tp':int((~h&v&y).sum()),'lost_tp':int((h&~v&y).sum()),'new_fp':int((~h&v&~y).sum()),'removed_fp':int((h&~v&~y).sum())}
    maxval=0.
    for i in inds:maxval=max(maxval,float(np.maximum(rawmap(raw[i],scale)-template,0).max()))
    assert maxval>0;hists=[ev.PixelHistogram(0.,maxval,n) for n in ev.HIST_BINS]
    for i,g in zip(inds,gt):
     candidate=np.maximum(rawmap(raw[i],scale)-template,0);_,num,_,weights=ev.components(g)
     for hist in hists:hist.add(candidate,g,weights,num)
    lo,hi=(h.result() for h in hists);delta=max(abs(hi[k]-lo[k]) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030'));assert delta<.001,(cls,seed,cond,delta);res['candidate']['pixel']={**hi,'histogram_max_abs_delta':delta}
    for arm,key in [('HiFusion','HF'),('Whole','W')]:
     b=basepix[cls,seed,cond,key];res[arm]['pixel']={k:float(b[k]) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030')};b=baseimg[cls,seed,cond,'HiFusion' if arm=='HiFusion' else 'W_same_readout'];assert all(abs(res[arm]['normal_cal'][k]-float(b[k]))<1e-9 for k in ('fpr','recall','FP','FN','TP','TN'))
    cells.append({'class':cls,'seed':seed,'condition':cond,'arms':res,'transitions_vs_HiFusion':trans})
    print(cls,seed,cond,'done',round(time.monotonic()-t,1),flush=True)
 summary={}
 for cond in CONDS:
  subset=[r for r in cells if r['condition']==cond];assert len(subset)==18;summary[cond]={}
  for arm in ('Whole','HiFusion','candidate'):
   summary[cond][arm]={'image':{mode:{k:float(np.mean([r['arms'][arm][mode][k] for r in subset])) for k in ('auroc','ap','recall','fpr')} for mode in ('normal_cal','fixed_test_5fp')},'pixel':{k:float(np.mean([r['arms'][arm]['pixel'][k] for r in subset])) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030')}}
 out={'scope':'six original classes, four conditions, historical exposed; unchanged candidate expanded after added-six outcomes; not confirmation','summary':summary,'cells':cells,'scores_seal_sha256':sha(ROOT/'original_scores_seal.json'),'evaluation_plan_sha256':sha(ROOT/'original_evaluation_plan.json'),'elapsed_seconds':time.monotonic()-start};(ROOT/'original_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
