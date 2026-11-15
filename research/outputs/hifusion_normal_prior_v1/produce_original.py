#!/usr/bin/env python3
"""Replay original six crop6 groups, no GT opened; separate output directory."""
import hashlib,json,os,pathlib,sys,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent;SOURCE=pathlib.Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');sys.path.insert(0,str(SOURCE));import pilot_core as core
CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum');SEEDS=(17,29,43)
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,o):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def rawmap(a,scale):return (.5*a[0]/scale['W']['iqr']+.5*a[1]/scale['H']['iqr']).astype(np.float32)
def main():
 t=time.monotonic();plan=read(ROOT/'original_six_plan.json');assert not (ROOT/'original_scores_seal.json').exists();assert sha(SOURCE/'protocol.json')==plan['source_protocol_sha256'] and sha(SOURCE/'pilot_core.py')==plan['source_core_sha256'];out={};pins={};maxerr=0
 for c in CLASSES:
  out[c]={}
  for seed in SEEDS:
   begin=time.monotonic();name=f'{c}_s{seed}';d=SOURCE/'groups'/name;assert sha(d/'score_receipt.json')==plan['source_receipts'][name];rcpt=read(d/'score_receipt.json')
   for n in ('index.json','scores.json','parameters.json','rawmaps.npy'):
    actual=sha(d/n);assert actual==rcpt['artifacts'][n],(name,n);pins[f'{name}/{n}']=actual
   idx=read(d/'index.json');rows=read(d/'scores.json');params=read(d/'parameters.json');assert len(idx)==len(rows);assert all(all(a[k]==b[k] for k in ('image','class_name','group','condition','seed')) for a,b in zip(idx,rows));raw=np.load(d/'rawmaps.npy',mmap_mode='r');assert raw.shape==(len(idx),3,448,448);fi=[i for i,r in enumerate(idx) if r['group']=='normal_fit'];ti=[i for i,r in enumerate(idx) if r['group']=='normal_threshold'];assert fi==list(range(50)) and ti==list(range(50,100))
   scale=params['scales'];fitmaps=np.stack([rawmap(raw[i],scale) for i in fi]);template=np.quantile(fitmaps,.9,axis=0,method='linear').astype(np.float32);scalars=np.empty((len(idx),2));orig=np.empty_like(scalars)
   for i in range(len(idx)):
    m=fitmaps[i] if i<50 else rawmap(raw[i],scale);orig[i]=core.top(m),float(m.max());dmap=np.maximum(m-template,0);scalars[i]=core.top(dmap),float(dmap.max())
   old=params['arms']['HiFusion'];check=np.maximum(core.z(orig[:,0],old['top']),core.z(orig[:,1],old['max']));oldscore=np.array([r['scores']['HiFusion'] for r in rows]);err=float(np.max(abs(check-oldscore)));maxerr=max(maxerr,err);assert err<=2e-5,(c,seed,err)
   top=core.fit(scalars[:50,0]);peak=core.fit(scalars[:50,1]);candidate=np.maximum(core.z(scalars[:,0],top),core.z(scalars[:,1],peak));assert np.isfinite(candidate).all();tau=float(np.sort(candidate[50:100])[48]);out[c][str(seed)]={'index':idx,'candidate_scores':candidate.tolist(),'candidate_threshold':tau,'old_scores':oldscore.tolist(),'old_threshold':old['threshold'],'whole_scores':[r['scores']['W_same_readout'] for r in rows],'whole_threshold':params['arms']['W_same_readout']['threshold'],'candidate_top_fit':top,'candidate_peak_fit':peak,'template_sha256':hashlib.sha256(template.tobytes()).hexdigest(),'baseline_score_max_error':err};print(name,'done',round(time.monotonic()-begin,1),flush=True)
 write(ROOT/'original_scores_sealed.json',out);write(ROOT/'original_scores_seal.json',{'status':'SEALED','plan_sha256':sha(ROOT/'original_six_plan.json'),'producer_sha256':sha(ROOT/'produce_original.py'),'scores_sha256':sha(ROOT/'original_scores_sealed.json'),'source_hashes':pins,'max_baseline_score_error':maxerr,'elapsed_seconds':time.monotonic()-t,'new_model_forwards':0,'training_updates':0,'GT_read':False});print('SEALED',flush=True)
if __name__=='__main__':main()
