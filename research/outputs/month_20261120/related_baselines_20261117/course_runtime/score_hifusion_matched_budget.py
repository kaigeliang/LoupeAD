"""Seal fixed, no-fit HiFusion scores from existing branch grids; never use GT."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;srcroot=root.parent;source=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source'));sys.path.insert(0,str(source));import pilot_core as core
sha=core.sha;expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';mf=root/'course_manifest.json';assert sha(mf)==expected;m=json.loads(mf.read_text());grids=root/'hifusion_native_grids';prior=json.loads((grids/'complete.json').read_text());assert prior['status']=='SCORES_COMPLETE' and prior['manifest_sha256']==expected
out=root/'hifusion_matched_budget';assert not out.exists();out.mkdir();protocol={'status':'FROZEN_BEFORE_EVALUATION','manifest_sha256':expected,'grid_seal_sha256':sha(grids/'complete.json'),'reference_budget':'K per class and seed, nested shared references','additional_fitting_normals':0,'calibration':'fixed first 20 training normals only to choose q95 threshold; not used for fitting','pixel_map':'0.5 * whole_cosine_distance_map + 0.5 * high_crop_cosine_distance_map','image_score':'top 1% mean of fused map (original core.top)','fusion_weights':[.5,.5],'scale':'fixed 1 for both branches; no fitted IQR','note':'Modified HiFusion scoring; distinct from earlier fit50-normalized HiFusion. No test labels or masks used in score producer.'};(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');records=[];start=time.monotonic()
for c,v in m['classes'].items():
 folder=grids/c;idx=json.loads((folder/'index.json').read_text());assert idx['manifest_sha256']==expected;cal=v['seeds']['0']['1']['calibration'];assert len(cal)==20;ids=cal+v['test'];assert len(set(ids))==len(ids);series={(s,k):np.empty(len(ids),np.float64) for s in m['seeds'] for k in m['shots']};ranges={(s,k):[float('inf'),float('-inf')] for s in m['seeds'] for k in m['shots']}
 for s in m['seeds']:
  for k in m['shots']:
   cell=v['seeds'][str(s)][str(k)];assert cell['calibration']==cal and len(cell['references'])==k and not set(cell['references'])&set(cal+v['test'])
 for i,im in enumerate(ids):
  p=folder/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz')
  with np.load(p,allow_pickle=False) as z:
   assert z['image'].item()==im and z['W'].shape[:2]==(3,4) and z['H'].shape[:2]==(3,4);keep=z['keep'];wh=tuple(z['wh'].tolist())
   for si,s in enumerate(m['seeds']):
    for ki,k in enumerate(m['shots']):
     w=core.render_whole(z['W'][si,ki]);h=core.stitch(z['H'][si,ki],wh,keep);mp=(.5*w+.5*h).astype(np.float32);assert np.isfinite(mp).all();series[s,k][i]=core.top(mp);r=ranges[s,k];r[0]=min(r[0],float(mp.min()));r[1]=max(r[1],float(mp.max()))
  if i%40==0:print('MATCHED_SCORE_PROGRESS',c,i+1,len(ids),'elapsed',round(time.monotonic()-start,1),flush=True)
 for s in m['seeds']:
  for k in m['shots']:
   key=f'{c}_s{s}_k{k}';p=out/(key+'.npz');assert not p.exists();np.savez_compressed(p,ids=np.array(ids),scores=series[s,k]);meta={'class':c,'seed':s,'k':k,'manifest_sha256':expected,'reference_ids':v['seeds'][str(s)][str(k)]['references'],'map_range_calibration_and_test':ranges[s,k],'scores_sha256':sha(p)};(out/(key+'.json')).write_text(json.dumps(meta,indent=2)+'\n');records.append({'class':c,'seed':s,'k':k,'scores_sha256':sha(p),'meta_sha256':sha(out/(key+'.json'))})
 print('MATCHED_CLASS_SEALED',c,flush=True)
assert len(records)==144;(out/'seal.json').write_text(json.dumps({'status':'SCORES_SEALED','manifest_sha256':expected,'protocol_sha256':sha(out/'protocol.json'),'cells':records,'elapsed_s':time.monotonic()-start},indent=2)+'\n');print('MATCHED_SCORE_COMPLETE',flush=True)
