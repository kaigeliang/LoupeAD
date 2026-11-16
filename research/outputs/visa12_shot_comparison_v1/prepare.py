"""CPU preparation and content audit before any new encoder work."""
from pathlib import Path
import json,hashlib,sys,shutil,os
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
OLD=Path.home()/'runs/subspacead_comparison_20261114'
BASE=Path.home()/'runs/hifusion_context_halo_20261115/source'
PRIOR=Path.home()/'runs/hifusion_dualscale_memory_20261116'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 p=read(ROOT/'protocol.json')
 for f,h in {**p['code_hashes'],**p['input_hashes']}.items():assert sha(ROOT/f)==h,f
 source=ROOT/'source';(source/'assets').mkdir(parents=True,exist_ok=True)
 for name in ('pilot_core.py','geometry.py'):shutil.copyfile(BASE/name,source/name)
 for name in ('third_party','weights'):(source/'assets'/name).symlink_to((BASE/'assets'/name).resolve(),target_is_directory=True)
 raw=OLD/'data/visual_anomaly_(visa)_dataset';(source/'assets/rgb').symlink_to(raw.resolve(),target_is_directory=True)
 sys.path.insert(0,str(source));import geometry
 m=read(ROOT/'inputs/full_manifest.json');specs=read(ROOT/'inputs/manifest.json')['classes'];expected={x['image']:x['image_audit']['sha256'] for x in m['samples']};pins={};sourcepins={}
 for f in [source/'pilot_core.py',source/'geometry.py',source/'assets/weights/dinov2_vits14_pretrain.pth',PRIOR/'runtime_code/src/subspacead/core/extractor.py',OLD/'code/src/subspacead/core/pca.py',OLD/'weights/dinov2-g-registers/model.safetensors']:
  sourcepins[str(f.resolve())]=sha(f)
 assert sha(source/'pilot_core.py')=='c3c3e5561da845d2847fb21a5b4371bd636cf2dff69ecdbaafada84dabb706d5'
 assert sha(source/'geometry.py')=='424aaf1250198e1cdac8374798fbc46240cba6ff2a64dc1b7a7722407c1a498f'
 assert sha(source/'assets/weights/dinov2_vits14_pretrain.pth')=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
 assert sha(PRIOR/'runtime_code/src/subspacead/core/extractor.py')=='dbfb890abfc9a66d5a7ab587e455cbf14e16804c9e81325258b57aae1c7152e6'
 assert sha(OLD/'weights/dinov2-g-registers/model.safetensors')=='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
 for base in (source/'assets/third_party/dinov2/dinov2',source/'assets/third_party/AnomalyDINO/src',PRIOR/'runtime_code/src'):
  for f in base.rglob('*.py'):sourcepins[str(f.resolve())]=sha(f)
 cells=[];reuse=[]
 for f,h in p['prior_subspace_hashes'].items():assert sha(PRIOR/f)==h,f
 receipt=read(PRIOR/'subspace/controller_receipt.json');assert receipt['status']=='COMPLETE'
 priorpre=read(PRIOR/'subspace/preflight.json');assert priorpre['memory_execution_plan_sha256']==sha(PRIOR/'subspace_memory_plan.json')
 assert receipt['memory_execution_plan_sha256']==sha(PRIOR/'subspace_memory_plan.json')
 priorhash={x['cell']:x['sha256'] for x in receipt['cells']}
 for c,spec in specs.items():
  assert len(spec['normal_fit'])==len(spec['normal_threshold'])==50
  assert spec['normal_fit']==m['p3_normal_split'][c]['normal_fit'] and spec['normal_threshold']==m['p3_normal_split'][c]['normal_threshold']
  assert spec['test']==m['classes'][c]['test']
  for seed in p['seeds']:
   assert spec['references'][str(seed)]==m['classes'][c]['references'][str(seed)]['4']
   assert spec['references'][str(seed)][:1]==m['classes'][c]['references'][str(seed)]['1']
  groups=[set(spec[g]) for g in ('normal_fit','normal_threshold','test')];assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
  refs=set(x for v in spec['references'].values() for x in v);assert not refs&set.union(*groups)
  for im in refs|set.union(*groups):
   f=raw/im;digest=sha(f);assert digest==expected[im],im;pins[str(f.resolve())]=digest
  parity=sorted(im for im in spec['test'] if '/Normal/' in im)[:2]
  rows=[dict(image=im,condition='clean',group='normal_threshold',path=str((raw/im).resolve())) for im in spec['normal_threshold']]
  rows += [dict(image=im,condition='clean',group='test',path=str((raw/im).resolve())) for im in spec['test']]
  for i,im in enumerate(spec['test']):
   dest=ROOT/'queries'/c/f'{i:04}.png'
   with Image.open(raw/im) as f:a=np.asarray(f.convert('RGB'))
   shifted=geometry.stress_rgb(a,'shift_12_m8');dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(shifted).save(dest)
   with Image.open(dest) as f:assert np.array_equal(np.asarray(f),shifted)
   pins[str(dest)]=sha(dest);rows.append(dict(image=im,condition='shift_12_m8',group='test',path=str(dest)))
  for k in (1,4):
   q=rows if k==1 else [dict(image=im,condition='clean',group='parity',path=str((raw/im).resolve())) for im in parity]+[r for r in rows if r['group']=='normal_threshold' or r['condition']=='shift_12_m8']
   qpath=ROOT/'queries'/f'{c}_k{k}.json';save(qpath,q);pins[str(qpath)]=sha(qpath)
   for seed in p['seeds']:
    tag=f'{c}_k{k}_s{seed}'
    if k==4 and c in p['reuse_shift_classes']:
     src=PRIOR/'subspace'/f'{c}_s{seed}.json';assert sha(src)==priorhash[f'{c}_s{seed}'];assert read(src)['preflight_sha256']==sha(PRIOR/'subspace/preflight.json');save(ROOT/'subspace'/f'{tag}.json',read(src));reuse.append(dict(cell=tag,source=str(src),source_sha256=sha(src),sha256=sha(ROOT/'subspace'/f'{tag}.json')));continue
    train=ROOT/'data'/f'k{k}'/str(seed)/c/'train/good';train.mkdir(parents=True,exist_ok=True)
    for im in spec['references'][str(seed)][:k]:(train/Path(im).name).symlink_to((raw/im).resolve())
    # The handler requires test paths but the score runner uses the explicit query list.
    (train.parent.parent/'test').symlink_to((OLD/'data/prepared/1cls'/c/'test').resolve(),target_is_directory=True)
    (train.parent.parent/'ground_truth').symlink_to((OLD/'data/prepared/1cls'/c/'ground_truth').resolve(),target_is_directory=True)
    assert len(list(train.iterdir()))==k
    cells.append(dict(cell=tag,class_name=c,k=k,seed=seed,queries=str(qpath),forward_views=2*k*31+2+len(q)))
 assert sum(x['forward_views'] for x in cells)==p['subspace_forward_views']
 assert len(cells)==63 and len(reuse)==9
 save(ROOT/'preflight.json',dict(status='PASS',input_hashes=pins,source_hashes=sourcepins,cells=cells,reused_subspace=reuse,protocol_sha256=sha(ROOT/'protocol.json'),test_images=sum(len(x['test']) for x in specs.values())))
 save(ROOT/'preflight_seal.json',dict(status='SEALED',preflight_sha256=sha(ROOT/'preflight.json'),protocol_sha256=sha(ROOT/'protocol.json')))
 print('CPU_PREFLIGHT_PASS',len(pins),sum(x['forward_views'] for x in cells),flush=True)
if __name__=='__main__':main()

def verify_preflight():
 p=read(ROOT/'protocol.json');seal=read(ROOT/'preflight_seal.json')
 assert seal['protocol_sha256']==sha(ROOT/'protocol.json') and seal['preflight_sha256']==sha(ROOT/'preflight.json')
 pre=read(ROOT/'preflight.json');assert pre['status']=='PASS'
 for f,h in {**pre['input_hashes'],**pre['source_hashes']}.items():assert sha(Path(f))==h,f
 for f,h in p['prior_subspace_hashes'].items():assert sha(PRIOR/f)==h,f
 return pre
