import json,torch,numpy as np
from pathlib import Path
from PIL import Image
from transformers import DINOv3ViTConfig,DINOv3ViTModel
from safetensors.torch import load_file
b=Path('/mnt/data/kaigeliang/strong_baselines_20261118');torch.set_num_threads(2);c=DINOv3ViTConfig.from_json_file(str(b/'config.json'));hf=DINOv3ViTModel(c).eval();hf.load_state_dict(load_file(b/'dinov3_hf_model.safetensors'),strict=True)
meta=torch.hub.load(str(b/'source/dinov3'),'dinov3_vitb16',source='local',pretrained=False).eval();meta.load_state_dict(torch.load(b/'dinov3_vitb16_hf_reverse_candidate.pth',weights_only=True),strict=True)
p='/mnt/data/kaigeliang/hiad_course_20261117/data/candle/Data/Images/Normal/0000.JPG';x=np.asarray(Image.open(p).convert('RGB').resize((224,224),Image.Resampling.BILINEAR));x=torch.from_numpy(x.copy()).permute(2,0,1)[None].float()/255;x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
with torch.inference_mode():
 hfo=hf(x,output_hidden_states=True); hstates=hfo.hidden_states; meta8=meta.get_intermediate_layers(x,n=8,return_class_token=False); diffs=[float((hf.norm(hstates[i+1])[:,5:]-meta8[i-4]).abs().max()) for i in range(4,12)]; print('PARITY_8LAYERS',diffs,flush=True); assert max(diffs)<1e-4
 a=hfo.last_hidden_state;bout=meta.forward_features(x);z=torch.cat([bout['x_norm_clstoken'][:,None],bout['x_storage_tokens'],bout['x_norm_patchtokens']],1);err=(a-z).abs();print('PARITY',a.shape,z.shape,'max',err.max().item(),'mean',err.mean().item(),flush=True);assert err.max()<1e-4
Path('/mnt/data/kaigeliang/strong_baselines_20261118/dinov3_parity.json').write_text(json.dumps({'status':'PASS','scope':'single clean normal candle image 224 FP32 CPU full last hidden state cls/register/patch','max_abs':err.max().item(),'mean_abs':err.mean().item(),'last8_layer_max_abs':diffs},indent=2))
