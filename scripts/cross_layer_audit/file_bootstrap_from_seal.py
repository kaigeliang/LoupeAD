"""Exact four-file bootstrap from sealed RIA L12 source distances, no NN."""
import csv,hashlib,itertools,json,sys,collections,time
from pathlib import Path
import numpy as np
RIA=Path('/data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02')
BASE=Path('/data/disk1/home/kgliang033/runs/file_level_replacement_v1/attempt02')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def top1(x):
 v=np.asarray(x).ravel();k=max(1,int(v.size*.01));return float(np.partition(v,v.size-k)[-k:].mean())
def main(manifest,output):
 t=time.monotonic();o=Path(output);assert not o.exists();rseal=json.loads((RIA/'seal.json').read_text());assert sha(RIA/'seal.json')=='7db96164bb8957be03e0d4bd9fe0a003edcba4980c3b94e7267a080049ab4d61' and rseal['status']=='PREDICTIONS_SEALED';assert sha(RIA/'predictions.json')==rseal['files']['predictions.json'] and sha(RIA/'thresholds.json')==rseal['files']['thresholds.json'];fs=json.loads((BASE/'execution_seal.json').read_text());assert sha(BASE/'file_replacement_records.json')==fs['records_sha256'];records=json.loads((BASE/'file_replacement_records.json').read_text());q=[r for r in records if r['layer']==12];assert len(q)==251
 rows=list(csv.DictReader(open(manifest)));assert sha(Path(manifest))=='3206adc4c4bed1e421066f31ac9376e8eef41fa40767820bf88d775664b7af93';pred={(r['dataset'],r['image']):r for r in json.loads((RIA/'predictions.json').read_text()) if r['role']=='test'};ths=json.loads((RIA/'thresholds.json').read_text());weights=collections.Counter(tuple(sorted(set(x))) for x in itertools.product(range(4),repeat=4));assert len(weights)==15 and sum(weights.values())==256;out=[]
 for r in q:
  ds,cl,img=r['dataset'],r['class_name'],r['image'];ref=ths[ds+'/'+cl]['references'];base=sorted({x['image_path'] for x in rows if x['dataset']==ds and x['class']==cl and x['role_candidate']=='base_reference'});assert ref==base and len(ref)==4;pr=pred[(ds,img)];path=RIA/pr['map'];assert sha(path)==pr['map_sha256']
  with np.load(path,allow_pickle=False) as z:
   d=z['source_distance'];full=z['full'];keep=z['keep'];loo=z['loo'];assert d.shape==(4,*full.shape) and keep.shape==full.shape and np.array_equal(np.min(d,axis=0),full) and top1(full)==r['baseline_score'];assert all(np.array_equal(np.min(np.delete(d,i,axis=0),axis=0),loo[i]) for i in range(4));ss=[{'sources':list(k),'multiplicity':w,'score':top1(np.min(d[list(k)],axis=0))} for k,w in sorted(weights.items())];sample=np.array([v['score'] for v in ss]);w=np.array([v['multiplicity'] for v in ss]);mu=float(np.average(sample,weights=w));sd=float(np.sqrt(np.average((sample-mu)**2,weights=w)));assert len(ss)==15 and sum(w)==256
  out.append({'dataset':ds,'class_name':cl,'image':img,'layer':12,'bootstrap_score_mean':mu,'bootstrap_score_sd':sd,'baseline_score':r['baseline_score'],'replacement_mean_abs_delta':r['replacement_mean_abs_delta'],'replacement_score_sd':float(np.std([v['score'] for v in r['candidates']])), 'reference_images':ref,'ria_map_sha256':pr['map_sha256'],'unique_source_subsets':ss})
 assert len(out)==251;data={'status':'EXACT_FINITE_FILE_BOOTSTRAP_NO_NN','rows':out,'query_count':251,'draws_per_query':256,'nonempty_unique_subsets':15,'source_order':'RIA thresholds references equals sorted seed0 filenames','distribution':'four image-source files drawn with replacement 4 times; rotations remain grouped; duplicates do not change hard-min bank; effective unique counts 1..4','scope':'all 251 previously exposed normal queries; L12 only; finite empirical bootstrap not independent physical source; no NN/encoder/GPU/GT/RGB','ria_seal_sha256':sha(RIA/'seal.json'),'replacement_seal_sha256':sha(BASE/'execution_seal.json'),'script_sha256':sha(Path(__file__)),'elapsed_seconds':time.monotonic()-t};o.parent.mkdir(parents=True,exist_ok=True);o.write_text(json.dumps(data,indent=2)+'\n');print('BOOTSTRAP_EXACT_COMPLETE',len(out),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
