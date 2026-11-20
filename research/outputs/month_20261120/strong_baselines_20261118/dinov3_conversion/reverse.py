"""Reverse Hugging Face official DINOv3 mapping into Meta DINOv3 torchhub state."""
import sys,re,hashlib,json
from pathlib import Path
import torch
from safetensors.torch import load_file
base=Path('/mnt/data/kaigeliang/strong_baselines_20261118');src=base/'dinov3_hf_model.safetensors';assert hashlib.sha256(src.read_bytes()).hexdigest()=='9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b'
hf=load_file(src);model=torch.hub.load(str(base/'source/dinov3'),'dinov3_vitb16',source='local',pretrained=False);state=model.state_dict();used=set()
def take(k):used.add(k);return hf[k]
state['cls_token']=take('embeddings.cls_token');state['storage_tokens']=take('embeddings.register_tokens');state['mask_token']=take('embeddings.mask_token').squeeze(1)
for q in ('weight','bias'):state['patch_embed.proj.'+q]=take('embeddings.patch_embeddings.'+q)
for i in range(12):
 h=f'layer.{i}.'; t=f'blocks.{i}.'
 for q in ('weight','bias'):
  state[t+'attn.qkv.'+q]=torch.cat([take(h+'attention.q_proj.'+q),take(h+'attention.k_proj.'+q) if q=='weight' else torch.zeros_like(hf[h+'attention.q_proj.bias']),take(h+'attention.v_proj.'+q)])
  for dst,ss in [('attn.proj','attention.o_proj'),('norm1','norm1'),('norm2','norm2'),('mlp.fc1','mlp.up_proj'),('mlp.fc2','mlp.down_proj')]:state[t+dst+'.'+q]=take(h+ss+'.'+q)
 for n in (1,2):state[t+f'ls{n}.gamma']=take(h+f'layer_scale{n}.lambda1')
for q in ('weight','bias'):state['norm.'+q]=take('norm.'+q)
assert used==set(hf),('unused',set(hf)-used);model.load_state_dict(state,strict=True);out=base/'dinov3_vitb16_hf_reverse_candidate.pth';assert not out.exists();torch.save(state,out);print('CONVERSION_COMPLETE',len(used),len(state),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
