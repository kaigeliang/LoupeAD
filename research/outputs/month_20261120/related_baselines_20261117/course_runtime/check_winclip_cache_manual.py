"""Normal-only validation of cached WinCLIP query embeddings and exact scoring."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from torchvision.transforms import v2,InterpolationMode
import open_clip.pretrained
root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';assert hashlib.sha256(mf.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';m=json.loads(mf.read_text());rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();weights=root/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt';assert hashlib.sha256(weights.read_bytes()).hexdigest()=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba';open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weights)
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
results=[]
with torch.inference_mode():
 for cls in ('candle','capsules','cashew'):
  v=m['classes'][cls];im=v['seeds']['0']['1']['calibration'][0];batch=read(im).unsqueeze(0).cuda();emb=model.encode_image(batch)
  for k in (1,4,8):
   refs=torch.stack([read(x) for x in v['seeds']['0'][str(k)]['references']]).cuda();model.setup(cls.replace('_',' '),refs);standard=model(batch)
   img,window,patch=emb;score=class_scores(img,model.text_embeddings,model.temperature,target_class=1);z=model._compute_zero_shot_scores(score,window);parts=[visual_association_score(patch,model.patch_embeddings).reshape((-1,*model.grid_size))];parts.extend(harmonic_aggregation(visual_association_score(emb,ref),model.grid_size,mask) for emb,ref,mask in zip(window,model.visual_embeddings,model.masks,strict=True));few=torch.stack(parts).mean(dim=0);score=(score+few.amax(dim=(-2,-1)))/2;heat=torch.nn.functional.interpolate(((z+few)/2).unsqueeze(1),size=batch.shape[-2:],mode='bilinear').squeeze(1)
   sd=float((score-standard.pred_score).abs().max());md=float((heat-standard.anomaly_map).abs().max());qeq=bool(np.array_equal(heat.cpu().numpy().astype(np.float16),standard.anomaly_map.cpu().numpy().astype(np.float16)));assert sd<1e-6 and md<1e-6 and qeq,(cls,k,sd,md,qeq)
   results.append({'class':cls,'k':k,'normal_image':im,'score_abs_max':sd,'map_abs_max':md,'float16_maps_equal':qeq});print('WIN_CACHE_PARITY',json.dumps(results[-1]),flush=True)
out=root/'course_runtime/winclip_cache_manual_normal_parity.json';assert not out.exists();out.write_text(json.dumps({'status':'PASS','scope':'3 normal images across 3 classes, K1/4/8; same checkpoint, separate forward vs reused query encoding','results':results},indent=2)+'\n');print('WIN_CACHE_MANUAL_PARITY_PASS',flush=True)
