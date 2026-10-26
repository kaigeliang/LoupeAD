"""Frozen, bounded DINOv2 information-path experiment. No training or scores.

Run --self-check on CPU before freezing; --run requires a sealed protocol and
source/weight assets. Outputs refuse replacement. CUDA concurrent occupancy is
recorded and explicitly authorized in protocol, never terminated by this code.
"""
import os
os.environ['XFORMERS_DISABLED'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import types
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def state_sha(model):
    digest = hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        digest.update(name.encode()+b'\0')
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def snapshot():
    def command(args):
        p = subprocess.run(args, capture_output=True, text=True)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    return {'time_unix': time.time(), 'loadavg': list(os.getloadavg()),
            'gpu': command(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu',
                            '--format=csv,noheader']),
            'processes': command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                                  '--format=csv,noheader'])}


def island_indices(grid=32, center=(16,16), radius=4, prefix=1):
    return torch.tensor([prefix+r*grid+c for r in range(center[0]-radius, center[0]+radius+1)
                         for c in range(center[1]-radius, center[1]+radius+1)], dtype=torch.long)


def allowed_mask(count, island):
    mask = torch.ones((count,count), dtype=torch.bool)
    mask[island, :] = False
    mask[island[:,None], island[None,:]] = True
    return mask


def attention_forward(mask):
    def forward(self, x, attn_bias=None, is_causal=False):
        assert attn_bias is None and not is_causal and not self.training
        b,n,c = x.shape
        qkv = self.qkv(x).reshape(b,n,3,self.num_heads,c//self.num_heads)
        q,k,v = [a.transpose(1,2) for a in torch.unbind(qkv,2)]
        result = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.0,is_causal=False)
        return self.proj_drop(self.proj(result.transpose(1,2).contiguous().view(b,n,c)))
    return forward


def self_check():
    """Independent explicit-softmax oracle on tiny FP64 tensors, no images."""
    torch.manual_seed(20261025)
    q,k,v = [torch.randn(2,3,10,4,dtype=torch.float64) for _ in range(3)]
    ids = torch.tensor([4,5,6])
    mask = allowed_mask(10,ids)
    assert int((~mask).sum()) == 3*7
    assert not mask[ids,0].any() and mask[0].all()
    actual = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    logits = q @ k.transpose(-2,-1) / 2
    logits[:,:,ids,:] = float('-inf')
    for i in ids:
        logits[:,:,i,ids] = (q[:,:,i:i+1,:] @ k[:,:,ids,:].transpose(-2,-1)).squeeze(-2)/2
    expected = torch.softmax(logits,dim=-1) @ v
    error = float((actual-expected).abs().max())
    assert error < 1e-12
    outside = torch.tensor([0,1,2,3,7,8,9])
    modified_k,modified_v = k.clone(),v.clone()
    modified_k[:,:,outside] += 10
    modified_v[:,:,outside] *= 5
    changed = F.scaled_dot_product_attention(q,modified_k,modified_v,attn_mask=mask)
    isolation_error = float((actual[:,:,ids]-changed[:,:,ids]).abs().max())
    assert isolation_error < 1e-12
    original = F.scaled_dot_product_attention(q,k,v)
    allow_all = F.scaled_dot_product_attention(q,k,v,attn_mask=torch.ones(10,10,dtype=torch.bool))
    assert torch.allclose(original,allow_all,atol=1e-12,rtol=0)
    assert torch.allclose(original[:,:,outside],actual[:,:,outside],atol=1e-12,rtol=0)
    full = allowed_mask(1025,island_indices())
    assert len(island_indices()) == 81 and int((~full).sum()) == 81*(1025-81)
    result = {'status':'PASS','script_sha256':sha(__file__),
              'explicit_fp64_softmax_max_error':error,'foreign_key_value_isolation_error':isolation_error,
              'blocked_edges_actual_mask':int((~full).sum()),'image_forwards':0,'device':'cpu',
              'checks':['boolean-mask semantics','prefix-key blocked','only island rows changed',
                        'full-allowed parity','unchanged outside query outputs','fixed 81-token geometry']}
    print(json.dumps(result))
    return result


def run(root):
    started = time.monotonic()
    protocol = json.loads((root/'protocol.json').read_text())
    assert sha(__file__) == protocol['runner_sha256']
    assert protocol['device'] == 'cuda' and protocol['max_image_forwards'] == 392
    assert protocol['concurrent_gpu_use_user_authorized'] is True
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == protocol['gpu_uuid']
    output = root/'results'
    assert not output.exists(), 'Never overwrite or automatically resume a frozen run'
    output.mkdir()
    forwards = 0
    write(output/'progress.json',{'state':'PREFLIGHT','image_forwards':0,'pid':os.getpid()})
    try:
        assets = json.loads((root/'asset_manifest.json').read_text())
        assert sha(root/'asset_manifest.json') == protocol['asset_manifest_sha256']
        assert assets['files']['dinov2_vits14_pretrain.pth'] == protocol['weight_sha256']
        for name,digest in assets['files'].items():
            assert sha(root/'assets'/name) == digest, name
        inputs = json.loads((root/'inputs/input_receipt.json').read_text())
        assert sha(root/'inputs/input_receipt.json') == protocol['input_receipt_sha256']
        rows = inputs['variants']
        assert len(rows) == 128 and inputs['normal_sources'] == 8
        arrays = []
        for row in rows:
            path = root/'inputs'/row['path']
            assert sha(path) == row['png_sha256']
            rgb = np.asarray(Image.open(path).convert('RGB'))
            assert rgb.shape == (448,448,3)
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == row['rgb_sha256']
            arrays.append(rgb.copy())
        # Byte-space factorial proof before any model call.
        keys = {(r['source_index'],r['context'],r['local_edit']):i for i,r in enumerate(rows)}
        assert len(keys) == 128
        for key,i in keys.items():
            s,c,e = key
            base = arrays[keys[(s,'original',e)]]
            assert np.array_equal(arrays[i][168:294,168:294],base[168:294,168:294])
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.manual_seed(20261025)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.set_per_process_memory_fraction(0.20)
        before = snapshot()
        assert protocol['gpu_uuid'] in before['gpu']['stdout']
        write(output/'resource_before.json',before)
        sys.path.insert(0,str(root/'assets'))
        from dinov2.hub.backbones import dinov2_vits14
        model = dinov2_vits14(pretrained=False)
        model.load_state_dict(torch.load(root/'assets/dinov2_vits14_pretrain.pth',
                                         map_location='cpu',weights_only=True),strict=True)
        model.eval().requires_grad_(False).cuda()
        assert len(model.blocks) == 12 and model.embed_dim == 384 and model.patch_size == 14
        assert model.num_register_tokens == 0 and not model.chunked_blocks
        assert model.patch_embed.proj.kernel_size == model.patch_embed.proj.stride == (14,14)
        assert model.patch_embed.proj.padding == (0,0) and isinstance(model.patch_embed.norm,torch.nn.Identity)
        assert model.norm.normalized_shape == (384,)
        assert all(not p.requires_grad for p in model.parameters())
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert all(b.attn.num_heads == 6 for b in model.blocks)
        frozen_state_sha = state_sha(model)
        torch.cuda.reset_peak_memory_stats()
        ids = island_indices().cuda()
        patch_ids = ids-1
        center = 16*32+16
        mask = allowed_mask(1025,island_indices()).cuda()
        all_allowed = torch.ones_like(mask)
        original_methods = [b.attn.forward for b in model.blocks]
        readouts, patch_hashes = {}, []
        hooks = []
        for depth in (3,6,9,12):
            def hook(_module,_args,out,d=depth):
                readouts[d] = out[:,center+1,:].detach().cpu().numpy().copy()
            hooks.append(model.blocks[depth-1].register_forward_hook(hook))
        def patch_hook(_module,_args,out):
            value = out[:,patch_ids,:].detach().cpu().numpy()
            patch_hashes.append(hashlib.sha256(value.tobytes()).hexdigest())
        hooks.append(model.patch_embed.register_forward_hook(patch_hook))
        mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        files, timings, parity = {}, [], []
        originals = [keys[(s,'original','none')] for s in range(1,9)]
        first_parity_features = {}

        def configure(arm):
            for i,block in enumerate(model.blocks):
                selected = arm in ('isolated','parity') or (arm == 'late2' and i >= 10)
                block.attn.forward = (types.MethodType(attention_forward(all_allowed if arm == 'parity' else mask),block.attn)
                                      if selected else original_methods[i])

        def encode(arm,i):
            nonlocal forwards
            assert forwards < protocol['max_image_forwards']
            assert time.monotonic()-started < protocol['wall_seconds_cap']
            configure(arm)
            rgb = arrays[i]
            x = torch.from_numpy(rgb.transpose(2,0,1).copy()).to('cuda',torch.float32)[None]/255
            x = (x-mean)/std
            readouts.clear();patch_hashes.clear()
            forwards += 1  # attempted calls count even if the kernel raises
            write(output/'progress.json',{'state':'RUNNING','image_forwards':forwards,
                                          'arm':arm,'input_index':i,'pid':os.getpid(),
                                          'elapsed_seconds':time.monotonic()-started})
            torch.cuda.synchronize();t = time.monotonic()
            with torch.inference_mode():
                features = model.get_intermediate_layers(x,n=[2,5,8,11],norm=True)
            torch.cuda.synchronize();seconds = time.monotonic()-t
            assert len(features) == 4 and len(patch_hashes) == 1
            norm = np.stack([f[0,center].cpu().numpy() for f in features])
            raw = np.stack([readouts[d][0] for d in (3,6,9,12)])
            island = features[-1][0,patch_ids].cpu().numpy()
            full = np.stack([f[0].cpu().numpy() for f in features]) if i in originals else None
            assert np.isfinite(norm).all() and np.isfinite(raw).all() and np.isfinite(island).all()
            relative = f'{arm}/{i:03d}.npz';path = output/relative
            path.parent.mkdir(exist_ok=True)
            assert not path.exists()
            np.savez_compressed(path,center_norm=norm,center_raw=raw,island_norm=island)
            files[relative] = {'sha256':sha(path),'patch_island_sha256':patch_hashes[0],
                               'source_index':rows[i]['source_index'],'context':rows[i]['context'],
                               'local_edit':rows[i]['local_edit']}
            timings.append({'arm':arm,'input_index':i,'seconds':seconds})
            return full

        # Original 8 count toward the 128 baseline inputs, not an extra pilot.
        for i in originals:
            first_parity_features[i] = encode('original',i)
            trial = encode('parity',i)
            reference = first_parity_features.pop(i)
            absolute = float(np.max(np.abs(trial-reference)))
            ref64,trial64 = reference.astype(np.float64),trial.astype(np.float64)
            ref64 /= np.linalg.norm(ref64,axis=-1,keepdims=True)
            trial64 /= np.linalg.norm(trial64,axis=-1,keepdims=True)
            unit_error = float(np.linalg.norm(ref64-trial64,axis=-1).max())
            parity.append({'input_index':i,'all_tokens_all_depths_max_abs':absolute,
                           'all_tokens_all_depths_max_unit_l2':unit_error})
            write(output/'parity.json',parity)
            assert absolute <= protocol['tolerances']['feature_max_abs']
            assert unit_error <= protocol['tolerances']['feature_unit_l2']
        for i in range(128):
            if i not in originals: encode('original',i)
        for arm in ('late2','isolated'):
            for i in range(128): encode(arm,i)
        assert forwards == 392
        for hook in hooks: hook.remove()
        assert state_sha(model) == frozen_state_sha, 'In-memory weights/buffers changed'
        for name,digest in assets['files'].items():
            assert sha(root/'assets'/name) == digest, ('ASSET_CHANGED',name)
        write(output/'resource_after.json',snapshot())
        receipt = {'status':'FORWARDS_COMPLETE_EVALUATION_PENDING','image_forwards':forwards,
                   'training_updates':0,'detector_predictions':0,'device':'cuda',
                   'gpu_uuid':protocol['gpu_uuid'],'runtime':{'python':sys.version,'torch':torch.__version__,
                   'cuda':torch.version.cuda,'numpy':np.__version__},'model':{'architecture':'dinov2_vits14',
                   'prefix_tokens':1,'register_tokens':0,'depth':12,'heads':6,'dim':384,'grid':[32,32]},
                   'script_sha256':sha(__file__),'protocol_sha256':sha(root/'protocol.json'),
                   'model_state_sha256_before_and_after':frozen_state_sha,
                   'asset_manifest_sha256':sha(root/'asset_manifest.json'),
                   'input_receipt_sha256':sha(root/'inputs/input_receipt.json'),
                   'wall_seconds':time.monotonic()-started,'sum_forward_seconds':sum(t['seconds'] for t in timings),
                   'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
                   'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
                   'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   'timing_limit':'Concurrent foreign GPU load; not isolated efficiency benchmark',
                   'files':files,'timings':timings,'parity':parity}
        write(output/'receipt.json',receipt)
        write(output/'progress.json',{'state':'COMPLETE','image_forwards':forwards,
                                     'elapsed_seconds':receipt['wall_seconds']})
        print(json.dumps({k:receipt[k] for k in ['status','image_forwards','wall_seconds',
                                                'sum_forward_seconds','peak_cuda_allocated_bytes']}),flush=True)
    except BaseException as error:
        write(output/'failure.json',{'status':'STOPPED','type':type(error).__name__,'error':str(error),
                                     'image_forwards_attempted':forwards,'elapsed_seconds':time.monotonic()-started})
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-check',action='store_true')
    ap.add_argument('--run',type=Path)
    args = ap.parse_args()
    if args.self_check: self_check()
    elif args.run: run(args.run)
    else: ap.error('select --self-check or --run')
