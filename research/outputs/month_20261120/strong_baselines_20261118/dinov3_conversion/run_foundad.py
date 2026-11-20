"""FoundAD official Trainer with offline verified DINOv3 and course reference views."""
import os,sys,json,argparse,hashlib,time
from pathlib import Path
import torch
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
base=Path('/mnt/data/kaigeliang/strong_baselines_20261118');repo=base/'source/FoundAD/foundad';sys.path.insert(0,str(repo));os.chdir(repo)
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--seed',type=int,default=0);ap.add_argument('--k',type=int,default=4);a=ap.parse_args();weight=base/'dinov3_vitb16_hf_reverse_candidate.pth';assert json.loads((base/'dinov3_parity.json').read_text())['status']=='PASS';assert hashlib.sha256(weight.read_bytes()).hexdigest()=='c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998'
original=torch.hub.load
def offline(repo_or_dir,model,*args,**kwargs):
 if repo_or_dir=='facebookresearch/dinov3' and model=='dinov3_vitb16':return original(str(base/'source/dinov3'),model,source='local',weights=str(weight))
 return original(repo_or_dir,model,*args,**kwargs)
torch.hub.load=offline
from src.train import Trainer
name=f'visa_k{a.k}_s{a.seed}';out=base/'foundad_course'/('smoke' if a.smoke else 'production')/name;assert not out.exists();out.mkdir(parents=True)
with initialize_config_dir(version_base='1.3',config_dir=str(repo/'configs')):cfg=compose(config_name='config',overrides=['app=train_dinov3','data.dataset=visa',f'data.data_name={name}',f'data.data_path={base}/normal_reference_views',f'optimization.epochs={1 if a.smoke else 2000}',f'app.logging.folder={out}'])
c=OmegaConf.to_container(cfg,resolve=True);c.update(c['app']);(out/'config.json').write_text(json.dumps(c,indent=2));os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT='41785',RANK='0',WORLD_SIZE='1');torch.distributed.init_process_group('nccl',rank=0,world_size=1);t=time.monotonic();trainer=Trainer(c);print('FOUNDAD_LOADER',len(trainer.loader.dataset),len(trainer.loader),flush=True);assert len(trainer.loader.dataset)==12*a.k;trainer.train();trainer._save_ckpt(trainer.epochs,step=trainer.epochs*len(trainer.loader));torch.distributed.destroy_process_group();(out/'complete.json').write_text(json.dumps({'status':'TRAIN_COMPLETE','k':a.k,'seed':a.seed,'epochs':trainer.epochs,'seconds':time.monotonic()-t,'smoke':a.smoke},indent=2));print('FOUNDAD_TRAIN_COMPLETE',flush=True)
