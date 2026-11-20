"""Anomalib WinCLIP+ on frozen VisA samples; inference only, no labels."""
import os, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms import InterpolationMode
import open_clip.pretrained
root=Path(__file__).resolve().parent.parent
manifest=root/'course_runtime/course_manifest.json'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
spec=json.loads(manifest.read_text())
affected={('capsules',1,8),('cashew',1,8),('chewinggum',1,8),('fryum',0,2),('fryum',0,4),('fryum',0,8)}
rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve()
weights=(root/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt').resolve()
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None: str(weights)
from anomalib.models.image.winclip.torch_model import WinClipModel
transform=v2.Compose([v2.PILToTensor(),v2.ToDtype(torch.float32,scale=True),v2.Resize((240,240),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
def read(im):
    with Image.open(rgb/im) as x: return transform(x.convert('RGB'))
assert torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(0.12,0)
torch.set_num_threads(2)
model=WinClipModel().eval().cuda()
# Anomalib 2.1 registers a forward hook per encode without removing it. Remove only
# the newly registered hook after each call; the hook still operates for that call.
original=model.encode_image
def encode_clean(*args,**kwargs):
    hooks=model.clip.visual.patch_dropout._forward_hooks
    old=set(hooks)
    try: return original(*args,**kwargs)
    finally:
        for key in set(hooks)-old: del hooks[key]
model.encode_image=encode_clean
outdir=root/'course_runtime/winclip_rerun';outdir.mkdir(exist_ok=True)
start=time.monotonic()
with torch.inference_mode():
 for c,s in spec['classes'].items():
  for seed in spec['seeds']:
   for k in spec['shots']:
    if (c,seed,k) not in affected: continue
    dest=outdir/f'{c}_s{seed}_k{k}.npz'
    if dest.exists(): raise RuntimeError(f'Existing output, refusing overwrite: {dest}')
    assert time.monotonic()-start<72*3600
    cell=s['seeds'][str(seed)][str(k)]
    refs=torch.stack([read(x) for x in cell['references']]).cuda()
    model.setup(c.replace('_',' '),refs)
    del refs
    ids=cell['calibration']+s['test'];scores=np.empty(len(ids),np.float32);maps=np.empty((len(ids),240,240),np.float16)
    for i,im in enumerate(ids):
      v=model(read(im).unsqueeze(0).cuda());scores[i]=float(v.pred_score.item());maps[i]=v.anomaly_map[0].detach().cpu().numpy().astype(np.float32)
      if i%50==0: print(c,seed,k,i,len(ids),'elapsed',round(time.monotonic()-start,1),'gpu_peak',torch.cuda.max_memory_allocated(),flush=True)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()
    tmp=outdir/f'.{c}_s{seed}_k{k}.tmp.npz';np.savez_compressed(tmp,ids=np.array(ids),scores=scores,maps=maps);os.replace(tmp,dest)
    print('COMPLETE',dest.name,flush=True)
print('COMPLETE_ALL',time.monotonic()-start,flush=True)
