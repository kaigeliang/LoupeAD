"""WinCLIP+ unfinished cells, query encoder once per class/image; preserve old outputs."""
import os,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from torchvision.transforms import v2,InterpolationMode
import open_clip.pretrained
root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';oldp=root/'visa12_baseline_v1_manifest.json';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(mf)=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c' and sha(oldp)=='8844d1ba20bcf8c76ac25be87fa3a6cb9a33d24b17100f6f9a4e633bf3680612';m=json.loads(mf.read_text());old=json.loads(oldp.read_text());assert json.loads((root/'course_runtime/winclip_cache_normal_parity.json').read_text())['status']=='PASS' and json.loads((root/'course_runtime/winclip_cache_manual_normal_parity.json').read_text())['status']=='PASS';rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();weights=root/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt';assert sha(weights)=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba';open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weights)
from anomalib.models.image.winclip.torch_model import WinClipModel,class_scores,harmonic_aggregation,visual_association_score
transform=v2.Compose([v2.PILToTensor(),v2.ToDtype(torch.float32,scale=True),v2.Resize((240,240),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
def read(im):
 with Image.open(rgb/im) as x:return transform(x.convert('RGB'))
torch.cuda.set_per_process_memory_fraction(.12);torch.set_num_threads(2);model=WinClipModel().eval().cuda();original=model.encode_image
def encode_clean(*args,**kwargs):
 hooks=model.clip.visual.patch_dropout._forward_hooks;old=set(hooks)
 try:return original(*args,**kwargs)
 finally:
  for key in set(hooks)-old:del hooks[key]
model.encode_image=encode_clean
out=root/'course_runtime/winclip_accel';assert not out.exists();out.mkdir();start=time.monotonic();affected={('capsules',1,8),('cashew',1,8),('chewinggum',1,8),('fryum',0,2),('fryum',0,4),('fryum',0,8)}
with torch.inference_mode():
 for c,v in m['classes'].items():
  pending=[]
  for seed in m['seeds']:
   for k in m['shots']:
    cell=v['seeds'][str(seed)][str(k)];oc=old['classes'][c]['seeds'][str(seed)][str(k)];key=f'{c}_s{seed}_k{k}';oldfile=root/'winclip_v1'/(key+'.npz')
    if (c,seed,k) in affected:continue
    assert cell['references']==oc['references'] and cell['calibration']==oc['calibration'] and v['test']==old['classes'][c]['test']
    if oldfile.exists():
     with np.load(oldfile,allow_pickle=False) as z:assert z['ids'].tolist()==cell['calibration']+v['test'] and np.isfinite(z['scores']).all()
     continue
    pending.append((seed,k,key,cell))
  if not pending:continue
  assert time.monotonic()-start<72*3600
  banks={}
  for seed,k,key,cell in pending:
   ref=torch.stack([read(im) for im in cell['references']]).cuda();model.setup(c.replace('_',' '),ref);banks[key]=([x.clone() for x in model.visual_embeddings],model.patch_embeddings.clone());del ref
  ids=pending[0][3]['calibration']+v['test'];assert all(x[3]['calibration']+v['test']==ids for x in pending);outputs={x[2]:(np.empty(len(ids),np.float32),np.empty((len(ids),240,240),np.float16)) for x in pending}
  for i,im in enumerate(ids):
   image,window,patch=model.encode_image(read(im).unsqueeze(0).cuda());zero_score=class_scores(image,model.text_embeddings,model.temperature,target_class=1);zero_map=model._compute_zero_shot_scores(zero_score,window)
   for seed,k,key,cell in pending:
    vis,patch_ref=banks[key];parts=[visual_association_score(patch,patch_ref).reshape((-1,*model.grid_size))]
    for emb,ref,mask in zip(window,vis,model.masks,strict=True):parts.append(harmonic_aggregation(visual_association_score(emb,ref),model.grid_size,mask))
    few=torch.stack(parts).mean(dim=0);score=(zero_score+few.amax(dim=(-2,-1)))/2;heat=torch.nn.functional.interpolate(((zero_map+few)/2).unsqueeze(1),size=(240,240),mode='bilinear').squeeze(1);scores,maps=outputs[key];scores[i]=float(score.item());maps[i]=heat[0].cpu().numpy().astype(np.float32)
   if i%25==0:print('WIN_ACCEL_PROGRESS',c,i+1,len(ids),'cells',len(pending),'elapsed',round(time.monotonic()-start,1),flush=True)
  for seed,k,key,cell in pending:
   scores,maps=outputs[key];assert np.isfinite(scores).all() and np.isfinite(maps).all();dest=out/(key+'.npz');assert not dest.exists();tmp=out/('.'+key+'.tmp.npz');np.savez_compressed(tmp,ids=np.array(ids),scores=scores,maps=maps);os.replace(tmp,dest);print('WIN_ACCEL_COMPLETE',key,flush=True)
print('WIN_ACCEL_COMPLETE_ALL',flush=True)
