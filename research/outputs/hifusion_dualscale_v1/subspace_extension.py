"""Bounded, image-score-only reuse of the frozen SubspaceAD pipeline on kgliangserver."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,time,csv
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'runs/subspacead_comparison_20261114'
SOURCE=Path.home()/'runs/hifusion_context_halo_20261115/source'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def prepare():
 p=read(ROOT/'protocol.json');out=ROOT/'subspace';out.mkdir(exist_ok=True)
 text=(OLD/'code/matched_main.py').read_text();assert sha(OLD/'code/matched_main.py')=='b71b4ac1ed6ee845dc5dfca6fdece897cad45c72013350350c1a5f6b29154ba3'
 # Preserve all author PCA fitting, extraction, preprocessing, scoring and aggregation.
 text=text.replace('        val_paths = handler.get_validation_paths()','        val_paths = []')
 needle='        test_paths = handler.get_test_paths()';assert text.count(needle)==1
 text=text.replace(needle,'        query_rows = json.load(open(os.environ["DUALSCALE_QUERIES"]))\n        test_paths = [Path(r["path"]) for r in query_rows]')
 end='                audit_rows.append({"path": str(path), "label": int(is_anomaly), "score": float(img_score)})';assert text.count(end)==1
 text=text[:text.index(end)+len(end)]+'''\n            if i % 20 == 0: print("SCORED", i, "FORWARD_VIEWS", _views, flush=True)
        result = []
        assert len(audit_rows) == len(query_rows)
        for q, r in zip(query_rows, audit_rows):
            assert q['path'] == r['path']
            result.append(dict(q, score=r['score']))
        with open(os.environ['DUALSCALE_OUTPUT'], 'w') as f:
            json.dump({'rows': result, 'forward_views': _views, 'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()}, f, indent=2)
        print('IMAGE_SCORES_SEALED', _views, flush=True)
'''
 wrapper='''
import json
_views = 0
_original_extract = FeatureExtractor.extract_tokens
def _count_extract(self, images, *args, **kwargs):
    global _views
    _views += len(images)
    assert _views <= 380, 'CELL_FORWARD_CAP'
    return _original_extract(self, images, *args, **kwargs)
FeatureExtractor.extract_tokens = _count_extract
torch.cuda.set_per_process_memory_fraction(0.48)
if __name__ == '__main__':
    main()
'''
 text+=wrapper;compile(text,'subspace_image_only.py','exec');runner=ROOT/'subspace_image_only.py';runner.write_text(text)
 sys.path.insert(0,str(SOURCE));import geometry
 m=read(SOURCE/'assets/manifest.json');sm=read(OLD/'manifest.json');pins={};queryfiles={}
 expected_rgb={x['image']:x['image_audit']['sha256'] for x in sm['samples']}
 assert sha(OLD/'weights/dinov2-g-registers/model.safetensors')=='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
 for c in p['classes']:
  oldrows=read(ROOT/'inputs'/c/'halo_index.json')['rows'];cal=[r for r in oldrows if r['group']=='normal_threshold'];tests=[r for r in oldrows if r['group']=='test' and r['condition']=='shift_12_m8'];parity=sorted([r for r in oldrows if r['group']=='test' and r['condition']=='clean' and '/Normal/' in r['image']],key=lambda r:r['image'])[:2]
  assert len(cal)==50 and len(parity)==2
  query=[];dest=ROOT/'subspace_queries'/c;dest.mkdir(parents=True,exist_ok=True)
  for seed in p['seeds']:
   a=m['classes'][c]['references'][str(seed)];b=sm['classes'][c]['references'][str(seed)]['4'];assert sorted(a)==sorted(b)
   actual=list((OLD/'data/matched'/str(seed)/c/'train/good').glob('*.JPG'));assert sorted(x.name for x in actual)==sorted(Path(x).name for x in a)
   assert not set(a)&{r['image'] for r in cal}
   for image in a:
    raw=SOURCE/'assets/rgb'/image;train=OLD/'data/matched'/str(seed)/c/'train/good'/Path(image).name;assert sha(raw)==sha(train);pins[str(raw)]=sha(raw)
  for j,r in enumerate(parity+cal+tests):
   raw=SOURCE/'assets/rgb'/r['image'];pins[str(raw)]=sha(raw);assert pins[str(raw)]==expected_rgb[r['image']]
   if r['condition']=='clean':path=raw.resolve()
   else:
    path=dest/f'{j:04d}.png'
    with Image.open(raw) as f:a=np.asarray(f.convert('RGB'))
    shifted=geometry.stress_rgb(a,r['condition']);Image.fromarray(shifted).save(path)
    with Image.open(path) as f:assert np.array_equal(np.asarray(f),shifted)
    pins[str(path)]=sha(path)
   query.append({'path':str(path),'image':r['image'],'condition':r['condition'],'group':('parity' if j<2 else r['group'])})
  qfile=out/f'{c}_queries.json';save(qfile,query);queryfiles[c]=str(qfile)
 sourcepins={str(f):sha(f) for f in (OLD/'code').rglob('*.py')}
 receipt={'status':'PREPARED','source_sha256':sha(OLD/'code/matched_main.py'),'generated_runner_sha256':sha(runner),'geometry_sha256':sha(SOURCE/'geometry.py'),'weight_sha256':'c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051','queries':queryfiles,'input_hashes':pins,'source_code_hashes':sourcepins,'expected_forward_views':sum((126+len(read(Path(q))))*3 for q in queryfiles.values()),'parity_tolerance':'abs error <=1e-4+1e-5*abs(original score)'}
 assert receipt['expected_forward_views']==3132
 save(out/'preflight.json',receipt);return receipt

def main():
 started=time.monotonic();p=read(ROOT/'protocol.json')
 for f,h in p['code_hashes'].items():assert sha(ROOT/f)==h
 for f,h in p['inputs'].items():assert sha(ROOT/f)==h
 assert not (ROOT/'subspace/controller_receipt.json').exists()
 r=prepare();records=[];env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONPATH=f'{OLD}/deps:{OLD}/code:{OLD}/code/src',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='GPU-33996de9-eec4-e94b-5ce9-97e14150f401')
 for c in p['classes']:
  for seed in p['seeds']:
   assert time.monotonic()-started<21600,'WALL_CAP'
   # Wait for enough memory; do not touch other users' processes.
   while True:
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True);free=int(gpu.strip().splitlines()[0])
    if free>=24576:break
    assert time.monotonic()-started<21600,'WAIT_WALL_CAP';print('WAIT_GPU',free,flush=True);time.sleep(30)
   assert sha(ROOT/'subspace_image_only.py')==r['generated_runner_sha256']
   tag=f'{c}_s{seed}';raw=ROOT/'subspace'/f'{tag}_raw.json';final=ROOT/'subspace'/f'{tag}.json';assert not raw.exists() and not final.exists()
   env['DUALSCALE_QUERIES']=r['queries'][c];env['DUALSCALE_OUTPUT']=str(raw)
   cmd=[str(Path.home()/'venvs/aiaa3201-p1p2/bin/python'),'-u',str(ROOT/'subspace_image_only.py'),'--dataset_name','visa','--dataset_path',f'data/matched/{seed}','--categories',c,'--image_res','672','--k_shot','4','--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt','weights/dinov2-g-registers','--aug_count','30','--pca_ev','0.99','--seed',str(seed),'--agg_method','mean','--vis_count','0','--outdir',str(ROOT/'subspace'/tag)]
   print('START',tag,flush=True)
   with (ROOT/'subspace'/f'{tag}.log').open('w') as f:proc=subprocess.run(cmd,cwd=OLD,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=min(3600,21600-(time.monotonic()-started)))
   assert proc.returncode==0,('SUBSPACE_FAILED',tag,proc.returncode)
   result=read(raw);assert result['forward_views']==126+len(read(Path(r['queries'][c])));original={('Anomaly' if Path(x['path']).parent.name=='bad' else 'Normal',Path(x['path']).name):float(x['score']) for x in csv.DictReader(open(ROOT/'inputs'/c/f'subspace_{seed}_clean.csv'))}
   errors=[]
   for q in result['rows']:
    if q['group']=='parity':
     expected=original[Path(q['image']).parent.name,Path(q['image']).name];err=abs(q['score']-expected);errors.append(err);assert err<=1e-4+1e-5*abs(expected),('PARITY_FAILED',tag,err)
   assert len(errors)==2
   result.update(parity_pass=True,parity_max_abs_error=max(errors),preflight_sha256=sha(ROOT/'subspace/preflight.json'));save(final,result)
   records.append({'cell':tag,'forward_views':result['forward_views'],'sha256':sha(final),'parity_max_abs_error':max(errors)})
   assert sum(x['forward_views'] for x in records)<=3300
   save(ROOT/'subspace/controller_receipt.json',{'status':'RUNNING','cells':records,'elapsed_seconds':time.monotonic()-started});print('DONE',records[-1],flush=True)
 assert sum(x['forward_views'] for x in records)==3132
 save(ROOT/'subspace/controller_receipt.json',{'status':'COMPLETE','cells':records,'elapsed_seconds':time.monotonic()-started})
 subprocess.run([sys.executable,str(ROOT/'evaluate.py')],check=True)
if __name__=='__main__':main()
