"""SubspaceAD batch-1 normal-only efficiency, same server as other baselines."""
import argparse, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
home=Path.home();root=home/'projects/related_baselines_setup_20261117/course_runtime'
old=home/'runs/subspacead_comparison_20261114';rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
mf=root/'course_manifest.json';assert sha(mf)=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
m=json.loads(mf.read_text());ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
dest=root/('subspace_efficiency_smoke' if a.smoke else 'subspace_efficiency')
if not a.smoke:assert json.loads((root/'subspace_efficiency_smoke'/'receipt.json').read_text())['status']=='PASS'
if dest.exists():raise RuntimeError(f'Refusing overwrite {dest}')
dest.mkdir();entry=root/'subspace_efficiency_main.py';assert sha(old/'weights/dinov2-g-registers/model.safetensors')=='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':f'{old}/deps:{old}/code:{old}/code/src','PYTHONUNBUFFERED':'1'})
python=str(home/'venvs/aiaa3201-p1p2/bin/python');recs=[]
for cls,v in m['classes'].items():
 if a.smoke and cls!='candle':continue
 for k in ([1] if a.smoke else m['shots']):
  cell=v['seeds']['0'][str(k)];refs=cell['references'];cal=cell['calibration'][:2] if a.smoke else cell['calibration'];assert len(refs)==k and not set(refs)&set(cal)
  key=f'{cls}_s0_k{k}';view=dest/'views'/key;train=view/cls/'train/good';test=view/cls/'test/good';train.mkdir(parents=True);test.mkdir(parents=True)
  for i,ref in enumerate(refs):(train/f'r{i:05}.JPG').symlink_to(rgb/ref)
  for i,im in enumerate(cal[:2]+cal):(test/f'q{i:05}.JPG').symlink_to(rgb/im)
  out=dest/'cells'/key;out.mkdir(parents=True)
  command=[python,'-u',str(entry),'--dataset_name','visa','--dataset_path',str(view),'--categories',cls,'--image_res','672','--k_shot',str(k),'--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt',str(old/'weights/dinov2-g-registers'),'--aug_count','30','--pca_ev','0.99','--seed','0','--agg_method','mean','--vis_count','0','--outdir',str(out),'--batch_size','1']
  print('START',key,flush=True)
  with (out/'run.log').open('w') as f:r=subprocess.run(command,cwd=old,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
  assert r.returncode==0,(key,r.returncode,out/'run.log')
  files=list(out.rglob('efficiency_cell.json'));assert len(files)==1,files
  z=json.loads(files[0].read_text());assert len(z['seconds'])==len(cal) and len(z['scores'])==len(cal)
  if a.smoke:
   import numpy as np
   prev=sorted((root/'subspace_course_smoke/cells/candle_s0_k1/adapted').rglob('raw448/q*.npz'));assert len(prev)==2
   ds=[abs(float(np.load(p)['score'])-s) for p,s in zip(prev,z['scores'])];assert max(ds)<2e-5,ds
   (dest/'receipt.json').write_text(json.dumps({'status':'PASS','first_two_score_abs_diff':ds,'tolerance':2e-5},indent=2)+'\n')
  rec={'class':cls,'seed':0,'k':k,'n':len(cal),'seconds':z['seconds'],'mean_s':sum(z['seconds'])/len(cal),'peak_gpu_allocated_bytes':z['peak_gpu_allocated_bytes'],'peak_gpu_reserved_bytes':z['peak_gpu_reserved_bytes']};recs.append(rec)
  (dest/'progress.json').write_text(json.dumps({'completed':len(recs),'total':1 if a.smoke else 48,'last':rec},indent=2)+'\n')
  print('EFFICIENCY_CELL',key,rec['mean_s'],flush=True)
summary={}
for k in ([1] if a.smoke else m['shots']):
 rows=[r for r in recs if r['k']==k];assert len(rows)==(1 if a.smoke else 12)
 summary[str(k)]={'mean_s_per_image':sum(r['mean_s'] for r in rows)/len(rows),'max_peak_gpu_allocated_bytes':max(r['peak_gpu_allocated_bytes'] for r in rows),'max_peak_gpu_reserved_bytes':max(r['peak_gpu_reserved_bytes'] for r in rows)}
(dest/'complete.json').write_text(json.dumps({'method':'SubspaceAD','manifest_sha256':sha(mf),'entry_sha256':sha(entry),'scope':'VisA12 seed0 K1/2/4/8, 20 calibration images each' if not a.smoke else 'candle K1 seed0 2 calibration images','timing':'batch1, two untimed warmups; PIL decode, preprocessing, backbone, scoring, 448 map resize; excludes setup/training and disk export','hardware_note':'shared GPU; no isolation; peak PyTorch process allocated/reserved after warmups','summary':summary,'records':recs},indent=2)+'\n')
print('EFFICIENCY_COMPLETE',flush=True)
