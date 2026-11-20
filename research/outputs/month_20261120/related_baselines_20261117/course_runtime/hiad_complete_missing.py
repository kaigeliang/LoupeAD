"""HiAD PatchCore, fixed 2048/512 recipe, frozen sample identities; inference has no GT."""
import os,json,copy,yaml,hashlib,time,shutil
from pathlib import Path
import numpy as np,cv2,torch
from easydict import EasyDict
from hiad.utils.split_and_gather import HRSample,MultiResolutionHRImageSpliter
from hiad.task import O2OTaskGenerator
from hiad.trainer import HRTrainer
from hiad.detectors import HRPatchCore

def main():
 affected={('capsules',1,8),('cashew',1,8),('chewinggum',1,8),('fryum',0,2),('fryum',0,4),('fryum',0,8)}
 root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';assert hashlib.sha256(mf.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';spec=json.loads(mf.read_text());start=time.monotonic()
 raw=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve()
 conf=yaml.safe_load((root/'source/cv-hiad-20261117/configs/patchcore.yaml').read_text());out=root/'course_runtime/hiad_completion';out.mkdir(exist_ok=True);old=json.loads((root/'visa12_baseline_v1_manifest.json').read_text());assert hashlib.sha256((root/'visa12_baseline_v1_manifest.json').read_bytes()).hexdigest()=='8844d1ba20bcf8c76ac25be87fa3a6cb9a33d24b17100f6f9a4e633bf3680612'
 for cls,c in spec['classes'].items():
  for seed in spec['seeds']:
   for k in spec['shots']:
    if (cls,seed,k) in affected: continue
    cell=c['seeds'][str(seed)][str(k)];before=old['classes'][cls]['seeds'][str(seed)][str(k)];assert cell['references']==before['references'] and cell['calibration']==before['calibration'] and c['test']==old['classes'][cls]['test']
    existing=root/'hiad_v1'/f'{cls}_s{seed}_k{k}'/'scores.npz'
    if existing.exists():
     with np.load(existing,allow_pickle=False) as z:
      assert z['ids'].tolist()==cell['calibration']+c['test'] and z['scores'].shape==(len(z['ids']),) and np.isfinite(z['scores']).all() and z['maps'].shape==(len(z['ids']),448,448) and np.isfinite(z['maps']).all()
     print('HIAD_VALIDATED_OLD',cls,seed,k,flush=True);continue
    assert shutil.disk_usage(out).free>20*1024**3,'INSUFFICIENT_DISK'
    assert time.monotonic()-start < 14*24*3600,'TIME_CAP'
    free,total=torch.cuda.mem_get_info();assert free>8*1024**3,('INSUFFICIENT_FREE_GPU',free)
    cell=c['seeds'][str(seed)][str(k)];folder=out/f'{cls}_s{seed}_k{k}';assert not folder.exists(),f'refusing overwrite {folder}';(folder/'checkpoints').mkdir(parents=True);(folder/'logs').mkdir()
    cfg=EasyDict(patch=copy.deepcopy(conf),thumbnail=copy.deepcopy(conf));cfg.patch.patch_size=512;cfg.thumbnail.thumbnail_size=512
    refs=[HRSample(image=str(raw/im),image_size=2048,clsname=cls,label=0,label_name='good') for im in cell['references']]
    indices=MultiResolutionHRImageSpliter(image_size=2048,patch_size=512,ds_factors=[0,1],stride=None);tasks=O2OTaskGenerator().create_tasks(refs,indices)
    trainer=HRTrainer(detector_class=HRPatchCore,config=cfg,batch_size=1,checkpoint_root=str(folder/'checkpoints'),log_root=str(folder/'logs'),seed=seed,tasks=tasks,fusion_weights=[.5,.5],early_stop_epochs=-1)
    trainer.train(train_samples=refs,gpu_ids=[0],val_config=None)
    ids=cell['calibration']+c['test'];scores=np.empty(len(ids),np.float32);maps=np.empty((len(ids),448,448),np.float32)
    for i in range(0,len(ids),8):
     batch=[HRSample(image=str(raw/im),image_size=2048,clsname=cls) for im in ids[i:i+8]]
     s,a=trainer.inference(test_samples=batch,gpu_ids=[0],return_results_only=True,evaluators=None)
     scores[i:i+len(batch)]=np.asarray(s,dtype=np.float32)
     for j,im in enumerate(a):maps[i+j]=cv2.resize(np.asarray(im,dtype=np.float32),(448,448),interpolation=cv2.INTER_LINEAR)
     print('HIAD_PROGRESS',cls,seed,k,min(i+8,len(ids)),len(ids),'elapsed',round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(scores).all() and np.isfinite(maps).all();tmp=folder/'scores.tmp.npz';np.savez_compressed(tmp,ids=np.array(ids),scores=scores,maps=maps);os.replace(tmp,folder/'scores.npz');print('HIAD_COMPLETE',cls,seed,k,flush=True)
 print('HIAD_COMPLETION_ALL',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
