"""HiAD course matrix on TAI, 4 independent GPU shards, group16 query batching."""
import os,json,copy,yaml,hashlib,time,shutil,sys,fcntl
from hiad_crop_detail import crop_sample
from pathlib import Path
import numpy as np,cv2,torch
from easydict import EasyDict
from hiad.utils.split_and_gather import MultiResolutionHRImageSpliter
from hiad.task import O2OTaskGenerator
from hiad.trainer import HRTrainer
from hiad.detectors import HRPatchCore

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def main():
 gpu=int(sys.argv[1]);assert gpu in range(4);arm=sys.argv[2];assert arm in ('original','low');root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(mf)==expected;spec=json.loads(mf.read_text());audit=json.loads((root/'input_audit.json').read_text());assert audit['status']=='PASS' and audit['manifest_sha256']==expected
 raw=root/'data';conf=yaml.safe_load((root/'source/cv-hiad-20261117/configs/patchcore.yaml').read_text());out=root/('outputs_low_detail' if arm=='low' else 'outputs_original_resume');out.mkdir(exist_ok=True)
 lock=(out/f'gpu{gpu}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 print('TAI_HIAD_ARM',arm,gpu,expected,sha(Path(__file__)),sha(Path(__file__).with_name('hiad_crop_detail.py')),flush=True)
 completed_dirs=[out]
 if arm=='original':completed_dirs.append(root/'outputs')
 attempts=out/'incomplete_attempts';attempts.mkdir(exist_ok=True)
 start=time.monotonic();cells=[(c,s,k) for c in spec['classes'] for s in spec['seeds'] for k in spec['shots']];assigned=[x for i,x in enumerate(cells) if i%4==gpu];assert len(assigned)==36
 for cls,seed,k in assigned:
  key=f'{cls}_s{seed}_k{k}'
  if any((directory/key/'scores.npz').exists() for directory in completed_dirs):
   continue
  folder=out/key
  if folder.exists():
   folder.rename(attempts/f'{key}_{time.time_ns()}')
  assert time.monotonic()-start<14*86400,'TIME_CAP';assert shutil.disk_usage(out).free>100*1024**3,'DISK_GUARD';free,_=torch.cuda.mem_get_info(gpu);assert free>8*1024**3,('INSUFFICIENT_GPU',free)
  c=spec['classes'][cls];cell=c['seeds'][str(seed)][str(k)];folder=out/f'{cls}_s{seed}_k{k}';assert not folder.exists(),f'NO_OVERWRITE {folder}';(folder/'checkpoints').mkdir(parents=True);(folder/'logs').mkdir()
  cfg=EasyDict(patch=copy.deepcopy(conf),thumbnail=copy.deepcopy(conf));cfg.patch.patch_size=512;cfg.thumbnail.thumbnail_size=512
  refs=[crop_sample(str(raw/im),arm,clsname=cls,label=0,label_name='good') for im in cell['references']];indices=MultiResolutionHRImageSpliter(image_size=2048,patch_size=512,ds_factors=[0,1],stride=None);tasks=O2OTaskGenerator().create_tasks(refs,indices)
  trainer=HRTrainer(detector_class=HRPatchCore,config=cfg,batch_size=1,checkpoint_root=str(folder/'checkpoints'),log_root=str(folder/'logs'),seed=seed,tasks=tasks,fusion_weights=[.5,.5],early_stop_epochs=-1);trainer.train(train_samples=refs,gpu_ids=[gpu],val_config=None)
  ids=cell['calibration']+c['test'];scores=np.empty(len(ids),np.float32);maps=np.empty((len(ids),448,448),np.float32)
  for i in range(0,len(ids),16):
   batch=[crop_sample(str(raw/im),arm,clsname=cls) for im in ids[i:i+16]];s,a=trainer.inference(test_samples=batch,gpu_ids=[gpu],return_results_only=True,evaluators=None);scores[i:i+len(batch)]=np.asarray(s,dtype=np.float32)
   for j,im in enumerate(a):maps[i+j]=cv2.resize(np.asarray(im,dtype=np.float32),(448,448),interpolation=cv2.INTER_LINEAR)
   print('TAI_HIAD_PROGRESS',gpu,cls,seed,k,min(i+16,len(ids)),len(ids),'elapsed',round(time.monotonic()-start,1),flush=True)
  assert np.isfinite(scores).all() and np.isfinite(maps).all();tmp=folder/'scores.tmp.npz';np.savez_compressed(tmp,ids=np.array(ids),scores=scores,maps=maps);os.replace(tmp,folder/'scores.npz');print('TAI_HIAD_COMPLETE',gpu,cls,seed,k,sha(folder/'scores.npz'),flush=True)
 print('TAI_HIAD_SHARD_COMPLETE',gpu,flush=True)
if __name__=='__main__':main()
