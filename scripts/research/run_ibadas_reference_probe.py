"""Frozen single-view DINO-NN reference-composition diagnostic. GT-free producer."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
os.environ['XFORMERS_DISABLED']='1'
os.environ['OMP_NUM_THREADS']='4'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def run(a):
 start=time.monotonic();p=json.loads((a.source/'protocol.json').read_text());m=json.loads((a.source/'manifest.json').read_text());iq=json.loads((a.source/'input_qualification.json').read_text());pins=json.loads((a.source/'source_pins.json').read_text())
 assert sha(a.source/'manifest.json')==p['manifest_sha256']==iq['manifest_sha256'];assert iq['status']=='QUALIFIED'
 assert sha(a.project/'weights/dinov2_vits14_pretrain.pth')==p['model']['weight_sha256']
 for path,h in pins['files'].items():
  if path.endswith('.py'):assert sha(a.project/'third_party/dinov2'/path)==h,('source',path)
 for f in iq['records']:assert sha(a.data/f['path'])==f['sha256'],f['path']
 assert not a.out.exists();a.out.mkdir(parents=True);(a.out/'features').mkdir();(a.out/'distances').mkdir()
 import numpy as np,torch
 from PIL import Image
 torch.set_num_threads(4);torch.manual_seed(17);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(p['budget']['gpu_peak_bytes']/torch.cuda.get_device_properties(0).total_memory,0);torch.cuda.reset_peak_memory_stats()
 sys.path.insert(0,str(a.project/'third_party/dinov2'));from dinov2.hub.backbones import dinov2_vits14
 model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(a.project/'weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True);model.eval().requires_grad_(False).to('cuda:0')
 mean=torch.tensor([.485,.456,.406],device='cuda:0').reshape(1,3,1,1);std=torch.tensor([.229,.224,.225],device='cuda:0').reshape(1,3,1,1);features={};count=0
 def check():
  assert time.monotonic()-start<p['budget']['wall_seconds'],'wall budget'
  assert torch.cuda.max_memory_allocated()<p['budget']['gpu_peak_bytes'],'memory budget'
 with torch.inference_mode():
  for f in m['rgb_files']:
   check();assert count<p['budget']['unique_forwards'];im=Image.open(a.data/f['path']).convert('RGB').resize((448,448),Image.Resampling.BICUBIC)
   t=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).unsqueeze(0).to(device='cuda:0',dtype=torch.float32)/255
   z=torch.nn.functional.normalize(model.forward_features((t-mean)/std)['x_norm_patchtokens'][0],dim=-1);count+=1
   arr=z.cpu().numpy();assert arr.shape==(1024,384) and np.isfinite(arr).all()
   name=hashlib.sha256(f['path'].encode()).hexdigest()[:20]+'.npy';dest=a.out/'features'/name;np.save(dest,arr);features[f['path']]=dict(path='features/'+name,sha256=sha(dest))
   if count%40==0:print('forward',count,'/',len(m['rgb_files']),flush=True)
  del model;torch.cuda.empty_cache();scored=[]
  for scene in m['scenes']:
   imgs=scene['calibration']+[q['image'] for q in m['queries'] if q['scene']==scene['scene']]
   for banks in scene['banks']:
    for arm in ['A','B','D']:
     check();bank=torch.cat([torch.from_numpy(np.load(a.out/features[f]['path'])) for f in banks[arm]]).to('cuda:0');ds=[]
     for f in imgs:
      q=torch.from_numpy(np.load(a.out/features[f]['path'])).to('cuda:0');d=(1-(q@bank.T).max(dim=1).values.clamp(-1,1)).cpu().numpy();assert d.shape==(1024,) and np.isfinite(d).all();ds.append(d)
     path=f"distances/{scene['scene']}_{banks['seed']}_{arm}.npy";np.save(a.out/path,np.stack(ds));scored.append(dict(scene=scene['scene'],seed=banks['seed'],arm=arm,images=imgs,calibration_n=len(scene['calibration']),path=path,sha256=sha(a.out/path)))
   print('scored scene',scene['scene'],flush=True)
 total_bytes=sum(f.stat().st_size for f in a.out.rglob('*') if f.is_file());assert total_bytes<p['budget']['output_bytes'];assert count==len(m['rgb_files'])==p['budget']['unique_forwards']
 result=dict(status='SCORES_COMPLETE_GT_NOT_READ',forward_count=count,seconds=time.monotonic()-start,gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_name=torch.cuda.get_device_name(0),condition='shared',torch_version=torch.__version__,numpy_version=np.__version__,protocol_sha256=sha(a.source/'protocol.json'),manifest_sha256=sha(a.source/'manifest.json'),producer_sha256=sha(__file__),feature_files=features,score_groups=scored,output_bytes=total_bytes)
 save(a.out/'score_complete.json',result);print({k:v for k,v in result.items() if k not in ['feature_files','score_groups']},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 try:run(a)
 except Exception as e:
  if a.out.exists():save(a.out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()))
  raise
