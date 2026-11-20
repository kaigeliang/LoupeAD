"""Normal-only HiAD batching benchmark against already-completed group-of-8 outputs."""
import os,copy,json,time,hashlib
from pathlib import Path
import numpy as np,cv2,torch,yaml
from easydict import EasyDict
from hiad.utils.split_and_gather import HRSample,MultiResolutionHRImageSpliter
from hiad.task import O2OTaskGenerator
from hiad.trainer import HRTrainer
from hiad.detectors import HRPatchCore

def main():
 root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';assert hashlib.sha256(mf.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';spec=json.loads(mf.read_text());ids=spec['classes']['candle']['seeds']['0']['1']['calibration'][:16]
 existing=root/'course_runtime/hiad_candle_normal16_baseline.npz'
 with np.load(existing,allow_pickle=False) as z:
  assert z['ids'][:16].tolist()==ids;expected_scores=z['scores'][:16].copy();expected_maps=z['maps'][:16].copy()
 free,_=torch.cuda.mem_get_info();assert free>10*1024**3,('INSUFFICIENT_GPU',free)
 out=root/'course_runtime/hiad_tai_train_parity';out.mkdir(exist_ok=False);(out/'logs').mkdir()
 conf=yaml.safe_load((root/'source/cv-hiad-20261117/configs/patchcore.yaml').read_text());cfg=EasyDict(patch=copy.deepcopy(conf),thumbnail=copy.deepcopy(conf));cfg.patch.patch_size=512;cfg.thumbnail.thumbnail_size=512
 raw=root/'data';refs=[HRSample(image=str(raw/im),image_size=2048,clsname='candle',label=0,label_name='good') for im in spec['classes']['candle']['seeds']['0']['1']['references']];indices=MultiResolutionHRImageSpliter(image_size=2048,patch_size=512,ds_factors=[0,1],stride=None);tasks=O2OTaskGenerator().create_tasks(refs,indices);(out/'checkpoints').mkdir()
 trainer=HRTrainer(detector_class=HRPatchCore,config=cfg,batch_size=1,checkpoint_root=str(out/'checkpoints'),log_root=str(out/'logs'),seed=0,tasks=tasks,fusion_weights=[.5,.5],early_stop_epochs=-1);trainer.train(train_samples=refs,gpu_ids=[0],val_config=None)
 samples=[HRSample(image=str(raw/im),image_size=2048,clsname='candle') for im in ids]
 start=time.monotonic();s,a=trainer.inference(test_samples=samples,gpu_ids=[0],return_results_only=True,evaluators=None);elapsed=time.monotonic()-start
 scores=np.asarray(s,dtype=np.float32);maps=np.stack([cv2.resize(np.asarray(x,dtype=np.float32),(448,448),interpolation=cv2.INTER_LINEAR) for x in a]);ds=np.abs(scores-expected_scores);dm=np.abs(maps-expected_maps)
 result={'scope':'16 normal calibration images candle seed0 K1; cross-server candle K1 training and 16 normal cal inference, original group8 on kliang vs TAI group16, same reference and internal batch1','images':ids,'elapsed_s_group16':elapsed,'max_abs_score_error':float(ds.max()),'max_abs_map_error':float(dm.max()),'all_scores_close_1e-5':bool(np.allclose(scores,expected_scores,rtol=1e-5,atol=1e-5)),'all_maps_close_1e-5':bool(np.allclose(maps,expected_maps,rtol=1e-5,atol=1e-5))}
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('HIAD_GROUP16_BENCH_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
