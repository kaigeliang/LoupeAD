"""Normal-only test of caching frozen author SubspaceAD query features.

Creates a new source/output directory and compares the cache-miss and cache-hit
scores/maps against the prior unmodified author-compatible K1 smoke outputs.
Does not read test images, labels, or edit the running producer.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

home=Path.home();old=home/'runs/subspacead_comparison_20261114';root=home/'projects/related_baselines_setup_20261117/course_runtime'
smoke=root/'subspace_course_smoke';baseline=smoke/'cells/candle_s0_k1/adapted'
assert json.loads((smoke/'smoke_receipt.json').read_text())['status']=='PASS'
dest=root/'subspace_query_cache_smoke'
if dest.exists():raise RuntimeError(f'Refusing overwrite {dest}')
dest.mkdir();cache=dest/'cache';cache.mkdir()
src=(smoke/'label_free_main.py').read_text()
old_block='''                (
                    tokens,
                    (h_p, w_p),
                    saliency_masks_batch,
                ) = extractor.extract_tokens(
                    pil_imgs,
                    args.image_res,
                    layers,
                    args.agg_method,
                    grouped_layers,
                    args.docrop,
                    use_clahe=args.use_clahe,
                    dino_saliency_layer=args.dino_saliency_layer,
                )'''
assert src.count(old_block)==1,src.count(old_block)
new_block='''                assert len(path_batch) == 1 and args.image_res == 672 and not args.docrop and not args.use_clahe and not args.patch_size and args.bg_mask_method is None
                import hashlib
                with open(path_batch[0], "rb") as _f:
                    _key = hashlib.sha256(_f.read()).hexdigest()
                _cache_dir = Path(os.environ["SUBSPACE_QUERY_CACHE"]) / category
                _cache_dir.mkdir(parents=True, exist_ok=True)
                _cache_file = _cache_dir / (_key + ".npz")
                if _cache_file.exists():
                    with np.load(_cache_file, allow_pickle=False) as _saved:
                        tokens = _saved["tokens"]
                        h_p, w_p = map(int, _saved["grid"])
                        saliency_masks_batch = _saved["saliency"]
                    assert tokens.shape == (1, h_p, w_p, 1536) and np.isfinite(tokens).all()
                    logging.info("QUERY_CACHE_HIT %s", _key)
                else:
                    tokens, (h_p, w_p), saliency_masks_batch = extractor.extract_tokens(
                        pil_imgs, args.image_res, layers, args.agg_method, grouped_layers,
                        args.docrop, use_clahe=args.use_clahe, dino_saliency_layer=args.dino_saliency_layer)
                    assert tokens.shape == (1, h_p, w_p, 1536) and np.isfinite(tokens).all()
                    _tmp = _cache_dir / (_key + ".tmp.npz")
                    np.savez(_tmp, tokens=tokens, grid=np.array([h_p, w_p]), saliency=saliency_masks_batch)
                    os.replace(_tmp, _cache_file)
                    logging.info("QUERY_CACHE_MISS %s", _key)
'''
src=src.replace(old_block,new_block)
compile(src,'cached_main.py','exec');patched=dest/'cached_main.py';patched.write_text(src)
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
 'PYTHONPATH':f'{old}/deps:{old}/code:{old}/code/src','SUBSPACE_QUERY_CACHE':str(cache),'PYTHONUNBUFFERED':'1'})
python=str(home/'venvs/aiaa3201-p1p2/bin/python')
dataset=smoke/'views/candle_s0_k1';weight=old/'weights/dinov2-g-registers'
def run(label):
 cmd=[python,'-u',str(patched),'--dataset_name','visa','--dataset_path',str(dataset),'--categories','candle',
 '--image_res','672','--k_shot','1','--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt',str(weight),
 '--aug_count','30','--pca_ev','0.99','--seed','0','--agg_method','mean','--vis_count','0','--outdir',str(dest/label)]
 with (dest/(label+'.log')).open('w') as f:r=subprocess.run(cmd,cwd=old,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
 assert r.returncode==0,(label,r.returncode)
 return sorted((dest/label).rglob('raw448/q*.npz'))
import numpy as np
prior=sorted(baseline.rglob('raw448/q*.npz'));assert len(prior)==2
miss=run('miss');hit=run('hit');assert len(miss)==len(hit)==2
metrics=[]
for p,a,b in zip(prior,miss,hit):
 with np.load(p,allow_pickle=False) as oldz,np.load(a,allow_pickle=False) as newz,np.load(b,allow_pickle=False) as hitz:
  s0=float(oldz['score']);s1=float(newz['score']);s2=float(hitz['score'])
  m0=oldz['anomaly_map'].astype(np.float32);m1=newz['anomaly_map'].astype(np.float32);m2=hitz['anomaly_map'].astype(np.float32)
  r={'id':p.stem,'baseline_vs_miss_score':abs(s0-s1),'miss_vs_hit_score':abs(s1-s2),
     'baseline_vs_miss_map':float(np.max(np.abs(m0-m1))),'miss_vs_hit_map':float(np.max(np.abs(m1-m2)))}
  assert max(r[k] for k in r if k!='id')<2e-5,r
  metrics.append(r)
assert len(list(cache.rglob('*.npz')))==2
assert (dest/'miss.log').read_text().count('QUERY_CACHE_MISS')==2
assert (dest/'hit.log').read_text().count('QUERY_CACHE_HIT')==2
receipt={'status':'PASS','scope':'candle K1 seed0, 2 normal calibration images, baseline vs cache miss vs cache hit',
 'threshold':2e-5,'results':metrics,'cached_main_sha256':hashlib.sha256(patched.read_bytes()).hexdigest(),
 'limits':'normal-only single class/K; query feature cache never changes the PCA reference fit'}
(dest/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('SUBSPACE_QUERY_CACHE_SMOKE_PASS',json.dumps(receipt),flush=True)
