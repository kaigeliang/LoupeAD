"""Fit fixed normal-only HiFusion scales and seal scores before GT evaluation."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;parent=root.parent;old=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source'));sys.path.insert(0,str(old));import pilot_core as core
manifest=root/'course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert core.sha(manifest)==expected;m=json.loads(manifest.read_text());src=root/'hifusion_native_grids';seal=json.loads((src/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expected
out=root/'hifusion_scores';assert not out.exists();out.mkdir();records=[]
def get(folder,im,si,ki):
 key=hashlib.sha256(im.encode()).hexdigest()[:20];z=np.load(folder/(key+'.npz'),allow_pickle=False);assert z['image'].item()==im;keep=z['keep'];wh=tuple(z['wh'].tolist());return core.render_whole(z['W'][si,ki]),core.stitch(z['H'][si,ki],wh,keep),core.stitch(z['L'][si,ki],wh,keep)
def maps(w,h,l,sc):
 a=w/sc['W']['iqr'];b=h/sc['H']['iqr'];v=l/sc['L']['iqr'];return {'WholeSame':w,'HiCrop':h,'LoFusion':(.5*a+.5*v).astype(np.float32),'HiFusion':(.5*a+.5*b).astype(np.float32),'HiFusionMax':np.maximum(a,b).astype(np.float32)}
def readout(a,p):return float(max(core.z(core.top(a),p['top']),core.z(float(a.max()),p['max'])))
for c,v in m['classes'].items():
 folder=src/c;idx=json.loads((folder/'index.json').read_text());assert idx['manifest_sha256']==expected
 for si,seed in enumerate(m['seeds']):
  for ki,k in enumerate(m['shots']):
   cell=v['seeds'][str(seed)][str(k)];fit=cell['hifusion_scale_fit'];cal=cell['calibration'];test=v['test'];assert len(fit)==50 and len(cal)==20 and not set(fit)&set(cal+test)
   fitmaps=[get(folder,im,si,ki) for im in fit];sc={b:core.fit([core.top(x[j]) for x in fitmaps]) for j,b in enumerate(('W','H','L'))};vals={a:[] for a in ('WholeSame','HiCrop','LoFusion','HiFusion','HiFusionMax')}
   for w,h,l in fitmaps:
    for a,mp in maps(w,h,l,sc).items():vals[a].append((core.top(mp),float(mp.max())))
   params={a:{'top':core.fit(np.array(z)[:,0]),'max':core.fit(np.array(z)[:,1])} for a,z in vals.items()};del fitmaps
   ids=cal+test;series={a:[] for a in ('WholeTop1','WholeSame','HiCrop','LoFusion','HiFusion','HiFusionMax')}
   ranges={a:[float('inf'),float('-inf')] for a in series}
   for im in ids:
    w,h,l=get(folder,im,si,ki);series['WholeTop1'].append(core.top(w));ranges['WholeTop1'][0]=min(ranges['WholeTop1'][0],float(w.min()));ranges['WholeTop1'][1]=max(ranges['WholeTop1'][1],float(w.max()))
    for a,mp in maps(w,h,l,sc).items():
     series[a].append(readout(mp,params[a]));ranges[a][0]=min(ranges[a][0],float(mp.min()));ranges[a][1]=max(ranges[a][1],float(mp.max()))
   assert all(np.isfinite(x).all() for x in series.values());dest=out/f'{c}_s{seed}_k{k}.npz';np.savez_compressed(dest,ids=np.array(ids),**{a:np.array(z,dtype=np.float64) for a,z in series.items()});meta=out/f'{c}_s{seed}_k{k}.json';meta.write_text(json.dumps({'class':c,'seed':seed,'k':k,'manifest_sha256':expected,'fit_ids':fit,'reference_ids':cell['references'],'scales':sc,'readout_parameters':params,'map_ranges_calibration_and_test':ranges,'scores_sha256':core.sha(dest)},indent=2)+'\n');records.append({'class':c,'seed':seed,'k':k,'scores_sha256':core.sha(dest),'parameters_sha256':core.sha(meta)});print('HF_SCORED',c,seed,k,flush=True)
assert len(records)==144;(out/'seal.json').write_text(json.dumps({'status':'SCORES_SEALED','manifest_sha256':expected,'cells':records,'readout':'WholeTop1 raw; other arms max of fit50-normalized top1 and max; fusion weights fixed','mean':'0.5*W/IQR_W+0.5*H/IQR_H','max':'max(W/IQR_W,H/IQR_H)'},indent=2)+'\n');print('HF_SCORING_COMPLETE',flush=True)
