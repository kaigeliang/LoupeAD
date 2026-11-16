"""Normal-only fixed dual-scale image scoring; no label file opened."""
from pathlib import Path
import json, hashlib, socket, time
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def fit(x):
 x=np.asarray(x,dtype=np.float64);assert len(x)==50 and np.isfinite(x).all()
 q1,med,q3=np.quantile(x,[.25,.5,.75]);iqr=float(q3-q1)
 assert iqr>1e-6*max(1,float(abs(x).max())), 'DEGENERATE_IQR'
 return {'median':float(med),'iqr':iqr}
def main():
 p=read(ROOT/'protocol.json');assert not (ROOT/'score_seal.json').exists()
 for f,h in p['inputs'].items(): assert sha(ROOT/f)==h,f
 for f,h in p['code_hashes'].items(): assert sha(ROOT/f)==h,f
 files={}
 for c in p['classes']:
  d=ROOT/'inputs'/c;ix=read(d/'halo_index.json');rows=ix['rows'];ids=ix['source_indices'];halo=read(d/'halo_scores.json');fi=[i for i,r in enumerate(rows) if r['group']=='normal_fit'];ti=[i for i,r in enumerate(rows) if r['group']=='normal_threshold'];assert len(fi)==len(ti)==50
  out={}
  for seed in p['seeds']:
   old=read(d/f'baseline_{seed}_scores.json');native=np.load(d/f'baseline_{seed}_native_top.npy');assert native.shape==(len(old),)
   for i,k in enumerate(ids): assert all(rows[i][v]==old[k][v] for v in ['image','group','condition'])
   vals={a:np.asarray([old[k]['scores'][a] for k in ids]) for a in ['HiFusion','AD_P']};vals['AnomalyDINO_controlled']=native[ids];vals['ContextHaloWeighted']=np.asarray(halo[str(seed)]['ContextHaloWeighted']['scores'])
   pars={a:fit(vals[a][fi]) for a in ['HiFusion','ContextHaloWeighted']}
   vals['DualScale']=sum(.5*(vals[a]-pars[a]['median'])/pars[a]['iqr'] for a in pars)
   out[str(seed)]={'fit':pars,'arms':{a:{'scores':s.tolist(),'threshold':float(np.sort(s[ti])[48])} for a,s in vals.items()}}
  dest=ROOT/f'{c}_scores.json';save(dest,{'rows':rows,'seeds':out});files[dest.name]=sha(dest)
 save(ROOT/'score_seal.json',{'status':'SEALED','host':socket.gethostname(),'time_unix':time.time(),'protocol_sha256':sha(ROOT/'protocol.json'),'files':files,'new_encoder_forwards':0,'training_updates':0,'test_labels_read':False})
 print('SCORES_SEALED',flush=True)
if __name__=='__main__':main()
