"""Read-only normal calibration and reference cache qualification; no NN."""
import csv,json,hashlib,time,sys,os,resource
from pathlib import Path
import numpy as np
A4=Path('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_full_20261110/attempt01')
REF=Path('/data/disk1/home/kgliang033/runs/cross_layer_seed_stability_v1/attempt01')
RIA=Path('/data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02')
B2=Path('/data/disk1/home/kgliang033/runs/cross_layer_b2_20261110/attempt01')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
def top(x):
 y=x.ravel();k=max(1,int(y.size*.01));return float(np.partition(y,y.size-k)[-k:].mean())
def main(manifest,outfile):
 start=time.monotonic();out=Path(outfile);assert not out.exists();m=Path(manifest);assert sha(m)=='3206adc4c4bed1e421066f31ac9376e8eef41fa40767820bf88d775664b7af93';rows=list(csv.DictReader(open(m)));assert len(rows)==715
 a=load(A4/'extraction_seal.json');assert sha(A4/'layer_feature_manifest.json')==a['feature_manifest_sha256'];assert sha(A4/'extraction_seal.json')=='853b85c8e41b7227fd276f24fd24d1432df56a96a09a7dd60b44c6b6be7dfca4';am=load(A4/'layer_feature_manifest.json');amap={r['view']['key']:r for r in am['records']}
 rs=load(REF/'extraction_seal.json');assert sha(REF/'reference_feature_manifest.json')==rs['manifest_sha256'] and sha(REF/'extraction_seal.json')=='253f1f9cae6cb873f800a51ed7dfbde14aa45f079847f1278e09342c2188d84a';rm=load(REF/'reference_feature_manifest.json');rmap={r['view']['key']:r for r in rm['records']}
 oldseal=load(RIA/'seal.json');assert sha(RIA/'seal.json')=='7db96164bb8957be03e0d4bd9fe0a003edcba4980c3b94e7267a080049ab4d61' and sha(RIA/'predictions.json')==oldseal['files']['predictions.json'];old={(r['dataset'],r['image']):r for r in load(RIA/'predictions.json') if r['role']=='calibration'}
 bs=load(B2/'prediction_seal.json');assert sha(B2/'prediction_seal.json')=='819ca0ccfcff7ad3a2c3501a1e1295310af3989305ee0c2113d2b30df47627c4' and sha(B2/'calibration_seal.json')==bs['calibration_seal_sha256'];bc=load(B2/'calibration_seal.json');assert sha(B2/'calibration_predictions.json')==bc['predictions_sha256'] and sha(B2/'thresholds.json')==bc['thresholds_sha256'];bcal={(r['dataset'],r['image']):r for r in load(B2/'calibration_predictions.json')};assert len(old)==len(bcal)==80
 records=[];sources=[r for r in rows if r['role_candidate'] in ('base_reference','replacement_candidate','calibration')];assert len(sources)==464 and len({r['view_key'] for r in sources})==464
 for i,r in enumerate(sources):
  role=r['role_candidate'];key=r['view_key'];expected=(rmap if role=='replacement_candidate' else amap)[key];assert expected['path']==r['feature_path'] and expected['feature_sha256']==r['feature_sha256'] and sha(Path(r['feature_path']))==r['feature_sha256'];grid=(int(r['grid_h']),int(r['grid_w']));v=expected['view'];assert tuple(v['grid'])==grid and (r['dataset'],r['class'],r['image_path'])==(v['dataset'],v['class_name'],v['image'])
  with np.load(r['feature_path'],allow_pickle=False) as z:
   assert tuple(z['grid'])==grid
   if role!='replacement_candidate':assert str(z['input_sha256'])==v['input_sha256']
   for l in ('L9','L12'):
    q=z[l];assert q.dtype==np.float32 and q.shape==(grid[0]*grid[1],384) and np.isfinite(q).all()
  rec={'dataset':r['dataset'],'class_name':r['class'],'role':role,'image':r['image_path'],'key':key,'feature_sha256':r['feature_sha256'],'grid':list(grid),'layers':[9,12]}
  if role=='calibration':
   oldr=old[(r['dataset'],r['image_path'])];b=bcal[(r['dataset'],r['image_path'])];assert b['feature_sha256']==r['feature_sha256'] and sha(RIA/oldr['map'])==oldr['map_sha256'] and sha(B2/b['map'])==b['map_sha256']
   with np.load(RIA/oldr['map'],allow_pickle=False) as x,np.load(B2/b['map'],allow_pickle=False) as y:
    k=x['keep'];assert k.dtype==np.bool_ and k.shape==grid and np.array_equal(k,y['keep']) and k.any();assert all(y[l].shape==grid and top(y[l])==b['scores'][l[1:]] for l in ('L9','L12'))
   rec.update({'ria_map_sha256':oldr['map_sha256'],'b2_map_sha256':b['map_sha256'],'keep_identity':'RIA_EQUALS_B2','old_score_replay_from_sealed_map':'EXACT'})
  records.append(rec)
  if (i+1)%100==0:print('CHECKED',i+1,'/464',flush=True)
 assert sum(r['role']=='calibration' for r in records)==80 and sum(r['role']=='base_reference' for r in records)==128 and sum(r['role']=='replacement_candidate' for r in records)==256
 payload={'status':'M2_ASSET_PREFLIGHT_PASS_NUMERICAL_PARITY_NOT_RUN','manifest_sha256':sha(m),'a4_seal_sha256':sha(A4/'extraction_seal.json'),'seed_seal_sha256':sha(REF/'extraction_seal.json'),'ria_seal_sha256':sha(RIA/'seal.json'),'b2_seal_sha256':sha(B2/'prediction_seal.json'),'script_sha256':sha(Path(__file__)),'counts':{'calibration_features':80,'base_reference_views':128,'replacement_views':256,'calibration_keep_matches':80,'old_cal_scores_replayed_from_saved_maps':80},'records':records,'scope':'source hashes, tensor grid/shape/dtype/finite; 80 RIA/B2 keep and old sealed score identity; no new 1NN, not actual bank-specific calibration parity; file roles not physical-source proof','wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'encoder_calls':0,'gpu_calls':0,'gt_reads':0,'nn_calls':0};out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(payload,indent=2)+'\n');print('M2_ASSET_PREFLIGHT_COMPLETE',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
