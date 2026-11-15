#!/usr/bin/env python3
"""Evaluate sealed normal spatial upper-envelope scores and pixel maps."""
import hashlib,json,os,pathlib,sys,time
import numpy as np
from PIL import Image
R=pathlib.Path(__file__).resolve().parent;PROJECT=R.parent.parent.parent;A=pathlib.Path(os.environ.get('HIFUSION_ARCHIVE','/Users/kaigeliang/datasets/visa12-hifusion-server-archive-20261114/payload'));MASKS=pathlib.Path(os.environ.get('HIFUSION_MASKS','/tmp/hifusion_pilot_masks_20261115'));F=R.parent/'p3_crop_boundary_v1/evidence/crop6_v1';E=R.parent/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1';sys.path.insert(0,str(F));import evaluate as ev
CLASSES=('macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4');SEEDS=(17,29,43)
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_text())
def rawmap(a,scale):return (.5*a[0]/scale['W']['iqr']+.5*a[1]/scale['H']['iqr']).astype(np.float32)
def main():
 start=time.monotonic();seal=load(R/'score_seal.json');assert seal['status']=='SEALED' and seal['scores_sha256']==sha(R/'scores_sealed.json') and seal['protocol_sha256']==sha(R/'protocol.json') and seal['producer_sha256']==sha(R/'produce.py')
 assert sha(R/'evaluate.py')==load(R/'evaluation_plan.json')['evaluator_sha256']
 scores=load(R/'scores_sealed.json');manifest=load(PROJECT/'research/course/visa12_v1/manifest.json');base=load(E/'added/metrics.json');assert sha(E/'added/metrics.json')==load(R/'evaluation_plan.json')['baseline_metrics_sha256'];lookup={(s['class_name'],s['image']):s for s in manifest['samples']};base_lookup={(r['category'],r['seed']):r for r in base['rows']};cells=[]
 for c in CLASSES:
  ids=manifest['classes'][c]['test'];samples=[lookup[c,i] for i in ids];y=np.array([s['label'] for s in samples],dtype=bool);assert sum(y)==100
  masks=[]
  for s in samples:
   if not s['label']:masks.append(np.zeros((448,448),bool));continue
   path=MASKS/s['mask'];assert sha(path)==s['mask_audit']['sha256'],str(path)
   with Image.open(path) as im: raw=np.asarray(im.convert('L'))>0
   assert int(raw.sum())==s['mask_audit']['positive_pixels'];masks.append(np.asarray(Image.fromarray(raw.astype(np.uint8)).resize((448,448),Image.Resampling.NEAREST),dtype=bool))
  components=[ev.components(gt) for gt in masks]
  for seed in SEEDS:
   startcell=time.monotonic();data=scores[c][str(seed)];raw=np.load(A/c/f'raw_s{seed}.npy',mmap_mode='r');old=load(A/c/'scores.json')['seeds'][str(seed)];scale=old['parameters']['scales'];fitmaps=np.stack([rawmap(raw[i],scale) for i in range(50)]);template=np.quantile(fitmaps,.90,axis=0,method='linear').astype(np.float32);assert hashlib.sha256(template.tobytes()).hexdigest()==data['template_sha256']
   arms={'candidate':np.asarray(data['candidate_scores'][100:]),'HiFusion':np.asarray(data['old_scores'][100:]),'Whole':np.asarray(data['whole_scores'][100:])};thresholds={'candidate':data['candidate_threshold'],'HiFusion':data['old_threshold'],'Whole':data['whole_threshold']};results={}
   for arm,v in arms.items():
    ranked=np.sort(v[~y])[::-1];assert ranked[4]!=ranked[5];fixed=float((ranked[4]+ranked[5])/2);results[arm]={'normal_cal':ev.detection_metrics(y,v,thresholds[arm]),'fixed_test_5fp':ev.detection_metrics(y,v,fixed)}
   hi=arms['HiFusion']>thresholds['HiFusion'];pred=arms['candidate']>thresholds['candidate'];trans={'gained_tp':int((~hi&pred&y).sum()),'lost_tp':int((hi&~pred&y).sum()),'new_fp':int((~hi&pred&~y).sum()),'removed_fp':int((hi&~pred&~y).sum())}
   maximum=0.
   for i in range(len(ids)):
    m=np.maximum(rawmap(raw[100+i],scale)-template,0);maximum=max(maximum,float(m.max()))
   assert maximum>0;hists=[ev.PixelHistogram(0.,maximum,n) for n in ev.HIST_BINS]
   for i,gt in enumerate(masks):
    m=np.maximum(rawmap(raw[100+i],scale)-template,0);_,num,_,weights=components[i]
    for h in hists:h.add(m,gt,weights,num)
   lo,hires=(h.result() for h in hists);diff=max(abs(hires[k]-lo[k]) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030'));assert diff<.001,(c,seed,diff)
   results['candidate']['pixel']={**hires,'histogram_max_abs_delta':diff}
   for arm in ('HiFusion','Whole'):
    field='HiFusion' if arm=='HiFusion' else 'W_same_readout';results[arm]['pixel']={k:base_lookup[c,seed]['pixel'][field][k] for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030')}
    b=base_lookup[c,seed]['image'][field]['rank49'];assert all(abs(results[arm]['normal_cal'][k]-b[k])<1e-9 for k in ('fpr','recall','FP','FN','TP','TN'))
   cells.append({'class':c,'seed':seed,'arms':results,'transitions_vs_HiFusion':trans,'max_map':maximum,'elapsed_seconds':time.monotonic()-startcell});print(c,seed,'done',round(time.monotonic()-startcell,1),flush=True)
 summary={}
 for arm in ('Whole','HiFusion','candidate'):
  summary[arm]={'image':{mode:{k:float(np.mean([r['arms'][arm][mode][k] for r in cells])) for k in ('auroc','ap','recall','fpr')} for mode in ('normal_cal','fixed_test_5fp')},'pixel':{k:float(np.mean([r['arms'][arm]['pixel'][k] for r in cells])) for k in ('pixel_ap','pixel_auroc','aupro_005','aupro_030')}}
 out={'scope':'six additional VisA classes, clean, historically exposed, K4 and seeds17/29/43; all classes reported; no selection on test','summary':summary,'cells':cells,'score_seal_sha256':sha(R/'score_seal.json'),'evaluation_plan_sha256':sha(R/'evaluation_plan.json'),'elapsed_seconds':time.monotonic()-start};(R/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
