"""Bounded normal-only parity: original WinCLIP outputs versus current environment."""
import os,json,hashlib
from pathlib import Path
import numpy as np,torch,open_clip.pretrained
from PIL import Image
from torchvision.transforms import v2,InterpolationMode
root=Path(__file__).resolve().parent.parent;old=root/'visa12_baseline_v1_manifest.json';assert hashlib.sha256(old.read_bytes()).hexdigest()=='8844d1ba20bcf8c76ac25be87fa3a6cb9a33d24b17100f6f9a4e633bf3680612';m=json.loads(old.read_text());rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();weight=root/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt';assert hashlib.sha256(weight.read_bytes()).hexdigest()=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba';open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weight)
from anomalib.models.image.winclip.torch_model import WinClipModel
tf=v2.Compose([v2.PILToTensor(),v2.ToDtype(torch.float32,scale=True),v2.Resize((240,240),interpolation=InterpolationMode.BICUBIC,antialias=True),v2.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
def read(im):
 with Image.open(rgb/im) as f:return tf(f.convert('RGB'))
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.08);model=WinClipModel().eval().cuda();results=[]
with torch.inference_mode():
 for cls in ('candle','capsules','cashew'):
  cell=m['classes'][cls]['seeds']['0']['1'];z=np.load(root/'winclip_v1'/f'{cls}_s0_k1.npz');ids=z['ids'].tolist();assert ids[:20]==cell['calibration'];model.setup(cls.replace('_',' '),torch.stack([read(x) for x in cell['references']]).cuda())
  for i in (0,1):
   v=model(read(ids[i]).unsqueeze(0).cuda());score=float(v.pred_score.item());err=abs(score-float(z['scores'][i]));fresh=v.anomaly_map[0].cpu().numpy();saved=z['maps'][i];assert saved.dtype==np.float16;maperr=float(np.max(abs(fresh-saved)));quant_err=float(np.max(abs(fresh.astype(np.float16).astype(np.float32)-saved.astype(np.float32))));assert err<2e-5 and quant_err<2e-6,(cls,i,err,maperr,quant_err);results.append({'class':cls,'image':ids[i],'score_abs_error':err,'unquantized_map_abs_max_error':maperr,'float16_quantized_map_abs_max_error':quant_err})
out=root/'course_runtime/winclip_old_environment_parity.json';assert not out.exists();out.write_text(json.dumps({'status':'PASS','scope':'six normal-calibration outputs only; compare after original float16 quantization; not independent encoder rerun of complete matrix, does not prove no pandas lazy imports','samples':results,'old_manifest_sha256':hashlib.sha256(old.read_bytes()).hexdigest()},indent=2)+'\n');print('WINCLIP_REUSE_PARITY_PASS',json.dumps(results),flush=True)
