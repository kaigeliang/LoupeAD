"""Fixed image-level complementary texture screen; CPU only."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from common import ROOT,OUT,sha256,save_json,verify_selection
P=ROOT/'research/outputs/lbp_complement_screen_v1/protocol.json'
PRIOR=ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json'

def token(s):return hashlib.sha256(s.encode()).hexdigest()[:16]
def ordered(paths):return sorted(paths,key=lambda x:hashlib.sha256(('lbp-complement-v1|'+x).encode()).hexdigest())
def scale(x):
 a=np.asarray(x,dtype=np.float64);m=float(np.median(a));return m,max(float(1.4826*np.median(np.abs(a-m))),1e-6)
def descriptor(path):
 import cv2
 from skimage.feature import local_binary_pattern
 image=cv2.imread(str(ROOT/'data/visa_p1/raw'/path),cv2.IMREAD_GRAYSCALE)
 if image is None:raise ValueError('IMAGE_DECODE:'+path)
 image=cv2.resize(image,(224,224),interpolation=cv2.INTER_AREA)
 code=local_binary_pattern(image,8,1,method='uniform').astype(np.uint8)
 cells=code.reshape(14,16,14,16).transpose(0,2,1,3).reshape(196,256)
 hist=np.zeros((196,10),dtype=np.float32)
 for b in range(10):hist[:,b]=np.sum(cells==b,axis=1)/256.
 if not np.isfinite(hist).all() or not np.allclose(hist.sum(1),1):raise ValueError('INVALID_HISTOGRAM')
 return hist

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args();p=json.loads(P.read_text())
 if p['runner_sha256']!=sha256(__file__):raise ValueError('RUNNER_PIN')
 for f,h in p['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_PIN:'+f)
 sel=verify_selection()
 if a.preflight:print(json.dumps({'status':'PASS','samples':len(sel['samples']),'protocol_sha256':sha256(P)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('OUTPUT_MUST_BE_NEW_RUN')
 out=a.output.resolve();out.mkdir(parents=True);start=time.monotonic();from scipy.spatial.distance import cdist
 old=json.loads(PRIOR.read_text());dino={(r['class_name'],r['seed'],r['image']):r['score'] for r in old if r['arm']=='score_mean'}
 if len(dino)!=672:raise ValueError('DINO_COUNT')
 rows=[];maps={};features={};fit_receipt=[]
 for cls in p['classes']:
  s=sel['classes'][cls];refs=sorted({x for q in s['references'].values() for x in q['4']});queries=s['queries']['normal']+s['queries']['anomaly'];cal=s['calibration'];split=ordered(cal);fit,threshold=split[:16],split[16:];allp=refs+queries+cal
  if len(set(allp))!=len(allp) or len(queries)!=24 or len(cal)!=32:raise ValueError('SELECTION_CONFLICT')
  fs={path:descriptor(path) for path in allp};features.update({token(path):v for path,v in fs.items()})
  for seed in p['seeds']:
   bank=np.concatenate([fs[x] for x in s['references'][str(seed)]['4']]);raw={}
   for path in queries+cal:
    dis=cdist(fs[path],bank,metric='cityblock');v=dis.min(axis=1);raw[path]=float(v.max());maps[f'{cls}_{seed}_{token(path)}']=v.astype(np.float32)
   rfit=[dino[cls,seed,x] for x in fit];tfit=[raw[x] for x in fit];rm,rs=scale(rfit);tm,ts=scale(tfit)
   fit_receipt.append({'class':cls,'seed':seed,'fit':fit,'threshold':threshold,'rotation_median':rm,'rotation_scale':rs,'texture_median':tm,'texture_scale':ts})
   for role,paths in [('development_query',queries),('fit',fit),('calibration',threshold)]:
    ordered_paths=ordered(paths);permutation={x:ordered_paths[(i+1)%len(ordered_paths)] for i,x in enumerate(ordered_paths)}
    for path in paths:
     rot=(dino[cls,seed,path]-rm)/rs;tex=(raw[path]-tm)/ts;sh=(raw[permutation[path]]-tm)/ts
     vals={'rotation':rot,'texture':tex,'max_fusion':max(rot,tex),'mean_fusion':(rot+tex)/2,'mismatch_max':max(rot,sh)}
     rows.extend({'class':cls,'seed':seed,'role':role,'image':path,'arm':arm,'score':float(v)} for arm,v in vals.items())
  print('PROGRESS',cls,'descriptor_images',len(allp),'rows',len(rows),'seconds',round(time.monotonic()-start,2),flush=True)
  if time.monotonic()-start>p['wall_seconds_cap']:raise TimeoutError('WALL_CAP')
 np.savez_compressed(out/'descriptors.npz',**features);np.savez_compressed(out/'patch_distances.npz',**maps);save_json(out/'fit_receipt.json',fit_receipt);save_json(out/'scores.json',rows)
 save_json(out/'seal.json',{'protocol_sha256':sha256(P),'scores_sha256':sha256(out/'scores.json'),'descriptors_sha256':sha256(out/'descriptors.npz'),'distances_sha256':sha256(out/'patch_distances.npz'),'fit_sha256':sha256(out/'fit_receipt.json'),'rows':len(rows),'descriptor_images':len(features),'model_forwards':0,'elapsed_seconds':time.monotonic()-start,'note':'Image-level development scoring sealed before evaluation; no masks decoded.'})
 print('SCORING_SEALED',len(rows),len(features),flush=True)
if __name__=='__main__':main()
