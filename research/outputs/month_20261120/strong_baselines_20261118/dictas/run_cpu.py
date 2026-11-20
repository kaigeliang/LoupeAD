"""Author DictAS components with exact VisA reference IDs; label-free exports."""
import os,sys,json,hashlib,time,shutil,argparse,types
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
root=Path.home()/'projects/related_baselines_setup_20261117';project=root/'strong_baselines_20261118';repo=project/'DictAS_cpu_device_patch';course=root/'course_runtime';asset=Path.home()/'runs/visa12_shot_comparison_20261116';rgb=asset/'source/assets/rgb';sys.path.insert(0,str(repo));os.chdir(repo)
from models.DictAS import MyDictionary
from models.model_CLIP import Load_CLIP,tokenize
from models.prompt_ensemble import encode_text_with_prompt_ensemble
from models.utils import norm_patch
weights=project/'weights/train_mvtec.pth';clip=Path.home()/'projects/aiaa3201/weights/ViT-L-14-336px.pt';mf=course/'course_manifest.json';full=asset/'inputs/full_manifest.json';config=repo/'open_clip_local/model_configs/ViT-L-14-336.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';assert sha(weights)=='6ece22e1fc22b6e953f8e614eb79e728644991c3642c4ada7d585fd590491b18';assert sha(clip)=='3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
m=json.loads(mf.read_text());hashes={r['image']:r['image_audit']['sha256'] for r in json.loads(full.read_text())['samples']}
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--k',type=int,choices=[1,2,4,8],default=4);a=ap.parse_args();device=a.device
if not a.smoke:
 r=project/'dictas_smoke/receipt.json';assert r.exists() and json.loads(r.read_text())['status']=='PASS'
out=project/('dictas_smoke_cpu_retry' if a.smoke else f'dictas_k{a.k}');assert not out.exists(),out;out.mkdir();assert shutil.disk_usage(project).free>20*1024**3
torch.set_num_threads(2);torch.manual_seed(222);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
if device=='cuda':torch.cuda.set_per_process_memory_fraction(.17)
args=types.SimpleNamespace(image_size=336,features_list=[6,12,18,24],scale_list=[1,3],sigm=6,alpha=.5,dataset='visa',k_shot=a.k,TEST_For_BESTSEGMENTATION=True,save_path=str(out/'official_test'),config_path=str(config),checkpoint_path=str(weights),pretrained_path=str(clip),data_path=str(rgb),anomaly_source_path='none')
model,_,pre=Load_CLIP(336,str(clip),device=device);model=model.eval().to(device);dictionary=MyDictionary(json.loads(config.read_text()),args).to(device).eval();checkpoint=torch.load(weights,map_location=device,weights_only=False);dictionary.load_state_dict(checkpoint['Mymodel'],strict=True);del checkpoint
(out/'protocol.json').write_text(json.dumps({'status':'FROZEN_BEFORE_SCORING','manifest_sha256':expected,'author_commit':'6d417b07240f230b85b62d209497319dd5a84472','author_weights_sha256':sha(weights),'clip_sha256':sha(clip),'script_sha256':sha(Path(__file__)),'preprocess':repr(pre),'features':args.features_list,'scale_list':args.scale_list,'sigma_at_336':6,'output':'raw 336 float32 maps and text probability; labels not read','device':device,'scope':'one normal calibration query, K4 seed0' if a.smoke else f'VisA12 K{a.k} seeds0/1/2'})+'\n')
verified=set()
def read(name):
 if name not in verified:assert sha(rgb/name)==hashes[name],name;verified.add(name)
 with Image.open(rgb/name) as x:return pre(x.convert('RGB'))
def bank(ids):
 x=torch.stack([read(i) for i in ids]).to(device);patch=[]
 for chunk in torch.split(x,4):
  _,_,p=model.encode_image(chunk,args.features_list);patch.append([norm_patch(t,True) for t in p])
 return [torch.cat([v[i] for v in patch],dim=0) for i in range(len(args.features_list))]
def getq(x):
 image,_,p=model.encode_image(x,args.features_list);image=image/image.norm(dim=-1,keepdim=True);return image,[dictionary.Value_Generator(norm_patch(t,True)) for t in p]
def calc(q,b,txt):
 image,patch=q;maps,_=dictionary(patch,b,mode='test');maps=[F.interpolate(z.unsqueeze(1),size=336,mode='bilinear',align_corners=True).squeeze() for z in maps];amap=torch.mean(torch.stack(maps,dim=0),dim=0);prob=(100.0*image.unsqueeze(1)@txt).softmax(dim=-1).squeeze()[1];return amap,prob
classes=['candle'] if a.smoke else list(m['classes']);t0=time.monotonic();records=[]
with torch.no_grad():
 for cls in classes:
  v=m['classes'][cls];seeds=[0] if a.smoke else m['seeds'];cells=[(s,v['seeds'][str(s)][str(a.k)]) for s in seeds];cal=cells[0][1]['calibration'];ids=cal[:1] if a.smoke else cal+v['test'];assert len(ids)==len(set(ids));text=encode_text_with_prompt_ensemble(model,[cls],tokenize,device)[cls].unsqueeze(0).float();bt=time.monotonic();banks={s:bank(c['references']) for s,c in cells};bt=time.monotonic()-bt
  folder=out/cls;folder.mkdir();mm=np.lib.format.open_memmap(folder/'raw_maps.npy',mode='w+',dtype=np.float32,shape=(len(ids),len(seeds),336,336));probs=np.empty((len(ids),len(seeds)),np.float32);mt=time.monotonic()
  for i,im in enumerate(ids):
   query=read(im).unsqueeze(0).to(device);q=getq(query)
   for j,(seed,cell) in enumerate(cells):
    amap,prob=calc(q,banks[seed],text);mm[i,j]=amap.cpu().numpy();probs[i,j]=float(prob.cpu())
   if i%20==0:print('DICTAS_PROGRESS',a.k,cls,i+1,len(ids),flush=True)
  mm.flush();del mm;np.save(folder/'text_scores.npy',probs);(folder/'index.json').write_text(json.dumps({'class':cls,'ids':ids,'seeds':seeds,'references':{str(s):c['references'] for s,c in cells},'raw_maps_sha256':sha(folder/'raw_maps.npy'),'scores_sha256':sha(folder/'text_scores.npy')},indent=2)+'\n');records.append({'class':cls,'queries':len(ids),'reference_setup_s':bt,'query_loop_s':time.monotonic()-mt})
  (out/'progress.json').write_text(json.dumps({'classes_completed':len(records),'total_classes':len(classes),'last':cls},indent=2)+'\n');print('DICTAS_CLASS_COMPLETE',cls,flush=True)
  if a.smoke:
   # Run author's unmodified test() loop with a fake normal-only Dataset and capture pre-metric outputs.
   class FakeDataset(torch.utils.data.Dataset):
    def __init__(self,root,transform,target_transform,mode,k_shot,args,dataset):self.transform=transform
    def get_cls_names(self):return [cls]
    def __len__(self):return 1
    def __getitem__(self,i):
     return {'img_ano':read(ids[0]),'img_good':torch.stack([read(x) for x in cells[0][1]['references']]),'img_ano_mask':torch.zeros(1,336,336),'cls_name':cls,'anomaly':0,'img_ano_path':str(rgb/ids[0])}
   fake=types.ModuleType('dataset');fake.MyDataset=FakeDataset;sys.modules['dataset']=fake
   import test as author
   author.Load_CLIP=lambda *x,**kw:(model,None,pre);author.MyDictionary=lambda *x,**kw:dictionary;author.encode_text_with_prompt_ensemble=lambda *x,**kw:{cls:text.squeeze(0)}
   captured={}
   def sink(res,*x,**kw):captured.update(res)
   author.calcuate_metric_pixel=sink
   orig=torch.cuda.is_available
   if device=='cpu':torch.cuda.is_available=lambda:False
   try:author.test(args)
   finally:torch.cuda.is_available=orig
   expected_map=np.load(folder/'raw_maps.npy',mmap_mode='r')[0,0];actual=np.asarray(captured['anomaly_maps'][0]);dm=float(np.max(np.abs(expected_map-actual)));ds=abs(float(probs[0,0])-float(captured['pr_sp'][0]));assert dm<2e-5 and ds<2e-5,(dm,ds)
   (out/'receipt.json').write_text(json.dumps({'status':'PASS','scope':'candle K4 seed0 first normal calibration image; official test() loop with injected normal-only dataset, same loaded checkpoint','max_map_abs':dm,'text_score_abs':ds,'device':device,'tolerance':2e-5},indent=2)+'\n')
if not a.smoke:(out/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','k':a.k,'manifest_sha256':expected,'classes':records,'elapsed_s':time.monotonic()-t0},indent=2)+'\n')
print('DICTAS_COMPLETE',a.k,'smoke',a.smoke,flush=True)
