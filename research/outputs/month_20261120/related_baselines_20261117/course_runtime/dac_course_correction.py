"""Anomalib tiled ensemble + PatchCore on frozen VisA sample IDs; queries unlabeled."""
import os,json,hashlib,time,shutil
from pathlib import Path
root=Path(__file__).resolve().parent.parent;os.environ['TORCH_HOME']=str(root/'weights/torch-hub');os.environ['TIMM_USE_OLD_CACHE']='1'
import numpy as np,cv2,torch
from anomalib.pipelines.tiled_ensemble import TrainTiledEnsemble,EvalTiledEnsemble
from anomalib.models import Patchcore
import anomalib.pipelines.tiled_ensemble.components.utils.helper_functions as helper
# Compatibility adapter: avoid passing a PreProcessor object through OmegaConf.
def make_model(config,*args,**kwargs):return Patchcore(*args,**{**config.get('init_args',{}),**kwargs})
helper.get_model=make_model
# Anomalib 2.1 tiler assumes gt_mask is present even for normal-only samples.
class SafeTileCollater:
 def __init__(self,tiler,tile_index,default_collate_fn):self.tiler,self.tile_index,self.default_collate_fn=tiler,tile_index,default_collate_fn
 def __call__(self,batch):
  b=self.default_collate_fn(batch)
  if b.gt_mask is None:b.gt_mask=torch.zeros((b.image.shape[0],b.image.shape[-2],b.image.shape[-1]),dtype=torch.bool)
  b.image=self.tiler.tile(b.image)[self.tile_index];b.gt_mask=self.tiler.tile(b.gt_mask.unsqueeze(1))[self.tile_index].squeeze(1);return b
helper.TileCollater=SafeTileCollater

def main():
 affected={('capsules',1,8),('cashew',1,8),('chewinggum',1,8),('fryum',0,2),('fryum',0,4),('fryum',0,8)}
 mf=root/'course_runtime/course_manifest.json';assert hashlib.sha256(mf.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';m=json.loads(mf.read_text());raw=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();out=root/'course_runtime/dac_rerun';out.mkdir(exist_ok=True);start=time.monotonic()
 for cls,c in m['classes'].items():
  for seed in m['seeds']:
   for k in m['shots']:
    if (cls,seed,k) not in affected: continue
    assert time.monotonic()-start<72*3600,'TIME_CAP';assert shutil.disk_usage(root).free>20*1024**3,'DISK_CAP';free,_=torch.cuda.mem_get_info();assert free>8*1024**3,('GPU_FREE_CAP',free)
    cell=c['seeds'][str(seed)][str(k)];ids=cell['calibration']+c['test'];folder=out/f'{cls}_s{seed}_k{k}';assert not folder.exists(),f'NO_OVERWRITE {folder}';(folder/'data/train').mkdir(parents=True);(folder/'data/query').mkdir()
    for i,im in enumerate(cell['references']):(folder/'data/train'/f'{i:05}.jpg').symlink_to(raw/im)
    for i,im in enumerate(ids):(folder/'data/query'/f'{i:05}.jpg').symlink_to(raw/im)
    cfg={'seed':seed,'accelerator':'cuda','default_root_dir':str(folder/'runs'),'tiling':{'image_size':[512,512],'tile_size':[256,256],'stride':256},'normalization_stage':'none','thresholding_stage':'tile','SeamSmoothing':{'apply':False,'sigma':2,'width':0.1},'data':{'class_path':'anomalib.data.Folder','init_args':{'name':f'{cls}_s{seed}_k{k}','root':str(folder/'data'),'normal_dir':'train','normal_test_dir':'query','train_batch_size':1,'eval_batch_size':4,'num_workers':0,'test_split_mode':'from_dir','val_split_mode':'none'}},'TrainModels':{'model':{'class_path':'Patchcore','init_args':{'backbone':'wide_resnet50_2.tv_in1k','coreset_sampling_ratio':0.1}},'trainer':{'enable_progress_bar':False,'logger':False,'limit_val_batches':0,'num_sanity_val_steps':0}}}
    (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n');p=TrainTiledEnsemble();runs=p._setup_runners(cfg);assert len(runs)==1;runs[0].run(cfg['TrainModels'],None)
    e=EvalTiledEnsemble(p.root_dir);runs=e._setup_runners(cfg);prev=None
    for r in runs[:2]:prev=r.run(cfg.get(r.generator.job_class.name,{}) or {},prev)
    assert prev is not None;scores=np.empty(len(ids),np.float32);maps=np.empty((len(ids),448,448),np.float32);seen=set()
    for batch in prev:
     for j,path in enumerate(batch.image_path):
      index=int(Path(path).stem);assert 0<=index<len(ids) and index not in seen;seen.add(index);scores[index]=float(batch.pred_score[j]);a=batch.anomaly_map[j].detach().cpu().numpy().squeeze();maps[index]=cv2.resize(a,(448,448),interpolation=cv2.INTER_LINEAR)
    assert len(seen)==len(ids) and np.isfinite(scores).all() and np.isfinite(maps).all();tmp=folder/'scores.tmp.npz';np.savez_compressed(tmp,ids=np.array(ids),scores=scores,maps=maps);os.replace(tmp,folder/'scores.npz');print('DAC_COMPLETE',cls,seed,k,'elapsed',round(time.monotonic()-start,1),flush=True)
 print('DAC_COMPLETE_ALL',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
