#!/usr/bin/env python3
"""Generate frozen-score prior candidate from archived HiFusion maps; never open test labels."""
import hashlib,json,os,pathlib,sys,time
import numpy as np
R=pathlib.Path(__file__).resolve().parent;PROJECT=R.parent.parent.parent;A=pathlib.Path(os.environ.get('HIFUSION_ARCHIVE','/Users/kaigeliang/datasets/visa12-hifusion-server-archive-20261114/payload')); E=R.parent/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1';F=R.parent/'p3_crop_boundary_v1/evidence/crop6_v1';sys.path.insert(0,str(F));import pilot_core as core
CLASSES=('macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4');SEEDS=(17,29,43)
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_text())
def write(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def rawmap(a,scale):return (.5*a[0]/scale['W']['iqr']+.5*a[1]/scale['H']['iqr']).astype(np.float32)
def readout(m):return (core.top(m),float(m.max()))
def fit(x):return core.fit(x)
def main():
 start=time.monotonic(); assert not (R/'score_seal.json').exists();run=load(E/'run_receipt.json');manifest=load(PROJECT/'research/course/visa12_v1/manifest.json'); assert sha(PROJECT/'research/course/visa12_v1/manifest.json')=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';out={};pin={};maxerr=0
 for c in CLASSES:
  d=A/c;receipt=load(d/'receipt.json');assert sha(d/'receipt.json')==run['groups'][c];assert sha(d/'scores.json')==receipt['files']['scores.json'];source=load(d/'scores.json');spec=manifest['classes'][c];parts=manifest['p3_normal_split'][c];expected=parts['normal_fit']+parts['normal_threshold']+spec['test'];assert source['images']==expected and len(parts['normal_fit'])==len(parts['normal_threshold'])==50
  out[c]={}
  for seed in SEEDS:
   t=time.monotonic();path=d/f'raw_s{seed}.npy';expected_hash=receipt['files'][path.name];actual=sha(path);assert actual==expected_hash,(c,seed);pin[f'{c}/{seed}']=actual;raw=np.load(path,mmap_mode='r');assert raw.shape==(len(expected),3,448,448)
   block=source['seeds'][str(seed)];params=block['parameters'];scale=params['scales'];fitmaps=np.empty((50,448,448),dtype=np.float32)
   for i in range(50):fitmaps[i]=rawmap(raw[i],scale)
   template=np.quantile(fitmaps,.90,axis=0,method='linear').astype(np.float32)
   scalars=np.empty((len(expected),2),np.float64);orig=np.empty_like(scalars)
   for i in range(len(expected)):
    m=fitmaps[i] if i<50 else rawmap(raw[i],scale);orig[i]=readout(m);scalars[i]=readout(np.maximum(m-template,0))
   old=params['arms']['HiFusion'];oldscore=np.maximum(core.z(orig[:,0],old['top']),core.z(orig[:,1],old['max']));err=float(np.max(abs(oldscore-np.asarray(block['scores']['HiFusion']))));maxerr=max(maxerr,err);assert err<=2e-5,(c,seed,err)
   top=fit(scalars[:50,0]);peak=fit(scalars[:50,1]);score=np.maximum(core.z(scalars[:,0],top),core.z(scalars[:,1],peak));tau=float(np.sort(score[50:100])[48]);assert np.isfinite(score).all()
   out[c][str(seed)]={'images':expected,'candidate_scores':score.tolist(),'candidate_threshold':tau,'old_scores':block['scores']['HiFusion'],'old_threshold':old['threshold'],'whole_scores':block['scores']['W_same_readout'],'whole_threshold':params['arms']['W_same_readout']['threshold'],'candidate_top_fit':top,'candidate_peak_fit':peak,'baseline_score_max_error':err,'template_sha256':hashlib.sha256(template.tobytes()).hexdigest()}
   print(c,seed,'done',round(time.monotonic()-t,1),'s',flush=True)
 write(R/'scores_sealed.json',out);write(R/'score_seal.json',{'status':'SEALED','protocol_sha256':sha(R/'protocol.json'),'producer_sha256':sha(R/'produce.py'),'scores_sha256':sha(R/'scores_sealed.json'),'source_map_sha256':pin,'old_manifest_sha256':sha(PROJECT/'research/course/visa12_v1/manifest.json'),'elapsed_seconds':time.monotonic()-start,'baseline_score_max_error':maxerr,'new_model_forwards':0,'training_updates':0,'test_labels_read':False})
 print('SEALED',flush=True)
if __name__=='__main__':main()
