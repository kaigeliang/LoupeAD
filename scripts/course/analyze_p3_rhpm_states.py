"""Post-freeze state usage, source choice, fallback and boundary diagnostics."""
import sys
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save
from scripts.course.run_p3_rhpm import OUT,raw_path,gzread

def main():
 assert read(OUT/'score_receipt.json')['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
 rows=gzread(OUT/'scores.json.gz');agg={}
 yy,xx=np.indices((32,32));block=((yy>=16)*2+(xx>=16)).ravel()
 for i,r in enumerate(rows):
  if r['role']!='test':continue
  key=(r['class_name'],r['condition']);a=agg.setdefault(key,dict(images=0,state_hist=[0]*9,decisions=0,disagreements=0,fallback_blocks=0,blocks=0,boundary_jumps_C0=0.,boundary_jumps_C2=0.,boundary_jumps_C3=0.,source_counts=[0]*4))
  p=raw_path(r['seed'],r['class_name'],r['image'],r['condition']);audit=gzread(p.with_suffix('.audit.json.gz'));shared=np.array(audit['C2']['states']);a['images']+=1
  with np.load(p) as z:
   d=z['distance'];keep=z['keep'].ravel().astype(bool)
   for k,v in enumerate(audit['C3']):
    states=np.array(v['states']);a['decisions']+=4;a['disagreements']+=int((states!=shared).sum());a['fallback_blocks']+=int(v['fallback']);a['blocks']+=1
    a['state_hist']=(np.array(a['state_hist'])+np.bincount(states,minlength=9)).tolist()
    target=np.where((block==k)&keep)[0]
    winners=d[target[:,None],np.arange(4)[None,:],states[None,:]].argmin(1)
    a['source_counts']=(np.array(a['source_counts'])+np.bincount(winners,minlength=4)).tolist()
   for arm in ['C0','C2','C3']:
    grid=z[arm];jump=(np.abs(grid[15,:]-grid[16,:]).mean()+np.abs(grid[:,15]-grid[:,16]).mean())/2
    a['boundary_jumps_'+arm]+=float(jump)
  if i%1000==0:print(i,flush=True)
 out=[]
 for (cls,c),a in agg.items():
  a.update(class_name=cls,condition=c,heldout_shared_disagreement_fraction=a['disagreements']/a['decisions'],fallback_fraction=a['fallback_blocks']/a['blocks'],core_boundary_fraction=(a['state_hist'][1]+a['state_hist'][7])/a['decisions'])
  for arm in ['C0','C2','C3']:a['boundary_jumps_'+arm]/=a['images']
  out.append(a)
 save(OUT/'state_diagnostics.json',dict(status='COMPLETE',rows=out,scope='descriptive repeated-seed decisions; selected multipliers are not identified physical exposures; boundary jump is diagnostic, not causal proof'))
if __name__=='__main__':main()
