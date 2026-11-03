"""Freeze a small public-data reference-composition diagnostic, without scores."""
import collections,hashlib,json
from pathlib import Path
root=Path('cache/ibadas_qualification/4ad35331f61152df1c5676bf91d8fe583cc3db61')
out=Path('research/outputs/ibadas_reference_probe_v1')
inv=json.loads((root/'rgb_tree_inventory.json').read_text());files={a['path']:a for f in inv['folders'] for a in f['entries']}
exclude={'test/000001/anomaly/rgb/00023.png','test/000001/anomaly/rgb/00237.png'}
def ordered(paths,salt):return sorted(paths,key=lambda p:hashlib.sha256((salt+'|'+p).encode()).hexdigest())
scenes=[];queries=[];selected=set();roles=collections.defaultdict(set)
for i in range(1,7):
 scene=f'{i:06}';pools={}
 for task in [1,2]:pools[task]=[p for p in files if p.startswith(f'train/real/{scene}/task{task}/rgb/')]
 calC=ordered(pools[1],'cal')[:15];calD=ordered(pools[2],'cal')[:15];cal=calC+calD
 for p in cal:selected.add(p);roles[p].add('cal')
 banks=[]
 for seed in [17,29,43]:
  c=ordered(set(pools[1])-set(cal),f'ref{seed}');d=ordered(set(pools[2])-set(cal),f'ref{seed}')
  bb=dict(seed=seed,A=c[:4],B=c[4:8],D=d[:4]);assert all(len(bb[k])==4 for k in ['A','B','D']);banks.append(bb)
  for arm in ['A','B','D']:
   for p in bb[arm]:selected.add(p);roles[p].add('reference')
 coco=json.loads((root/f'test/{scene}/annotations.coco.json').read_text());cats={a['id']:a['name'] for a in coco['categories']};ann=collections.defaultdict(set)
 for a in coco['annotations']:ann[a['image_id']].add(cats[a['category_id']])
 groups=collections.defaultdict(list)
 for im in coco['images']:
  p=f'test/{scene}/'+im['file_name']
  if p in exclude:continue
  tags=ann[im['id']];g='clean' if im['classification']=='empty_clean' else 'nuisance_only' if im['classification']=='empty_dirty' else 'cooccurring' if any(t.startswith('nuisance_') for t in tags) else 'residual_only'
  groups[g].append(p)
 counts={}
 for g in ['clean','nuisance_only','residual_only','cooccurring']:
  picked=ordered(groups[g],'query')[:4];counts[g]=dict(available=len(groups[g]),selected=len(picked))
  for p in picked:
   selected.add(p);roles[p].add('eval');queries.append(dict(image=p,scene=scene,group=g,residual_mask=p.replace('/rgb/','/mask_residual/') if g in ['residual_only','cooccurring'] else None,nuisance_mask=p.replace('/rgb/','/mask_nuisance/') if g in ['nuisance_only','cooccurring'] else None))
 scenes.append(dict(scene=scene,calibration=cal,banks=banks,query_group_counts=counts))
assert all(len(r)==1 for r in roles.values());assert not selected & exclude
m=dict(revision=root.name,scenes=scenes,queries=queries,excluded_paths=sorted(exclude),rgb_files=[dict(path=p,bytes=files[p]['size'],sha256=files[p]['lfs']['oid'],role=next(iter(roles[p]))) for p in sorted(selected)])
with (out/'manifest.json').open('x') as f:json.dump(m,f,indent=2);f.write('\n')
protocol=dict(status='FROZEN_BEFORE_NEW_INFERENCE',purpose='Known simple control: reference-composition utility, not a proposed novel method or author reproduction',source_revision=root.name,manifest_sha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),model=dict(backbone='DINOv2 ViT-S/14 frozen patch tokens, L2 normalization, full frame',source_commit='7764ea0f912e53c92e82eb78a2a1631e92725fc8',weight_sha256='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',geometry='Actual decoded PNG ->448x448 PIL bicubic, ImageNet mean/std. One 0-degree view. No foreground mask, training or author preprocessing.',distance='1-max cosine similarity to K4*1024 reference tokens; no extra coreset',image_score='Mean largest10 token distances',map='cv2 INTER_LINEAR resize32->448, scipy gaussian sigma4, float32'),arms={'A':'4 clean references','B':'4 other clean references, disjoint from A within seed','D':'4 dirty references; semantic normals for residual-only criterion'},seeds=[17,29,43],calibration='Same30 normal images per scene for all arms/seeds:15clean+15dirty, separate from reference/eval. Image threshold=max calibration score; pixel threshold=max per-cal-map q0.999 using numpy linear quantile. Strict >.',primary='On co-occurring query images, D must reduce nuisance-region mean response >=10% relative to each A/B, while preserving residual-region mean to within5%; equally average query then seed then scene. >=4 of6 scenes must have positive nuisance reduction against both controls. Denominator <=1e-6 is INCONCLUSIVE, not clipped.',secondary_gate='D may not increase total normal FP or decrease total residual TP versus either A or B at their own fixed normal-calibrated thresholds. Also report all scenes/seeds, image AUROC and pixel AP; no winner selection.',outcome_boundary='Even a pass only supports a known simple control under this development diagnostic, not CVPR novelty or causal isolation of nuisance.',budget=dict(unique_forwards=len(selected),wall_seconds=1200,gpu_peak_bytes=4*1024**3,input_download_bytes=1200*1024**2,output_bytes=2*1024**3,training_updates=0),limits=['All data development; no independent generalization claim','Pose/background/material differ between clean and dirty normal pools; no same-physical-instance causal effect','Single-view/no-mask configuration is an explicit diagnostic baseline, not official AnomalyDINO','Missing residual-only group in a scene stays empty; no replacement','GT masks only consumed after scoring; no GT-dependent features or thresholds','Do not modify old VisA protocols or use supplemental data to replace required VisA evaluation'])
with (out/'protocol.json').open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
print(dict(rgb=len(selected),rgb_bytes=sum(x['bytes'] for x in m['rgb_files']),eval=len(queries),cal=sum(len(s['calibration']) for s in scenes),groups=[s['query_group_counts'] for s in scenes]))
