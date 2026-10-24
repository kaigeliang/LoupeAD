"""Scalar-loop distance, normal thresholds, frozen map hits and decision replay."""
import sys,csv,math,gzip
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.joint_calibration.core import B,ROOT,CM,AF,OUT,read,gz,sha,save

def oracle(x,bank,exclude=None):
 ds=sorted(math.hypot(max(x[0]-b[0],0),max(x[1]-b[1],0)) for j,b in enumerate(bank) if j!=exclude)
 return math.fsum(ds[:5])/5

def main():
 models=read(B/'normal01/models.json');tau=read(B/'normal01/thresholds.json');params=read(CM/'parameters/primary.json');raw={(r['configuration'],r['image']):r for r in gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz') if r['role']!='test'};extra={(r['configuration'],r['image']):r for r in read(OUT/'scores02/scalar_features.json') if r['role']=='additional_threshold'}
 def vec(g,l,ep):return [(g-ep['fit']['global']['median'])/ep['fit']['global']['scale'],(l-ep['fit']['local']['median'])/ep['fit']['local']['scale']]
 checks=0
 for key,mm in models.items():
  cls,seed=key.rsplit('_',1);cid='ad_common448_k4_s'+seed
  for e,m in mm.items():
   cfg='ac_common448' if e=='AC' else cid
   for j,i in enumerate(m['fit_ids']):
    r=raw[cfg,i];x=vec(r['global_score'],r['local_max'],params[cid][cls]['experts'][e]);assert all(abs(a-b)<1e-12 for a,b in zip(x,m['bank'][j]));assert abs(oracle(x,m['bank'],j)-m['loo_scores'][j])<1e-10;checks+=2
   assert abs(math.sqrt(math.fsum(v*v for v in m['loo_scores'])/50)-m['rms'])<1e-12;checks+=1
 normal=list(csv.DictReader((B/'normal01/scores.csv').open()))
 for r in normal:
  key=r['class_name']+'_'+r['seed'];cid='ad_common448_k4_s'+r['seed'];values=[]
  for e,m in models[key].items():
   cfg='ac_common448' if e=='AC' else cid;i=r['image'];v=(raw if (cfg,i) in raw else extra)[cfg,i];x=vec(v['global_score'],v['local_max'],params[cid][r['class_name']]['experts'][e]);values.append((oracle(x,m['bank'])-m['median'])/m['rms'])
  assert abs(math.fsum(values)/2-float(r['score']))<1e-10;checks+=1
 for key,t in tau.items():
  cls,seed=key.rsplit('_',1);vals=sorted(float(r['score']) for r in normal if r['class_name']==cls and r['seed']==seed);assert len(vals)==203 and vals[195]==t;checks+=1
 ss={(r['class_name'],str(r['seed']),r['condition'],r['image']):r for r in gz(AF/'scores.json.gz') if r['role']=='test'}
 with gzip.open(AF/'components.csv.gz','rt') as f:components={(r['class_name'],r['seed'],r['condition'],r['image'],r['arm']):r for r in csv.DictReader(f)}
 rows=list(csv.DictReader((B/'evaluation01/predictions.csv').open()));truth={r['image']:str(int(r['label'])) for r in read(ROOT/'research/outputs/course_p1p2/manifest.json')['samples'] if r['role']=='test'};testchecks=0
 for r in rows:
  k=tuple(r[n] for n in ('class_name','seed','condition','image'));s=ss[k];key=r['class_name']+'_'+r['seed'];cid='ad_common448_k4_s'+r['seed'];values=[]
  for e,m in models[key].items():
   x=vec(s['scores'][e],s[e.lower()+'_map_max'],params[cid][r['class_name']]['experts'][e]);values.append((oracle(x,m['bank'])-m['median'])/m['rms'])
  score=math.fsum(values)/2;assert abs(score-float(r['score']))<1e-10;assert int(score>tau[key])==int(r['JOINT203']);assert truth[r['image']]==r['label'];testchecks+=3
  c=components.get(k+('Amulti',),{})
  for field in ('small_regions','small_hits','hits'):assert int(r[field])==int(c.get(field,0));testchecks+=1
 pp=list(csv.DictReader((B/'evaluation01/protection.csv').open()));losses=list(csv.DictReader((B/'evaluation01/new_misses.csv').open()))
 for p in pp:
  rr=[r for r in rows if all(r[k]==p[k] for k in ('class_name','seed','condition'))];base=p['baseline'];lost=[r for r in rr if int(r[base]) and not int(r['JOINT203']) and int(r['small_regions'])>0]
  assert len(lost)==int(p['newly_lost_small_images']);assert sum(int(r['small_hits'])*(int(r['JOINT203'])-int(r[base])) for r in rr)==int(p['small_joint_hits_delta']);testchecks+=2
 for base in ('EA203','EA50'):
  expected={(r['class_name'],r['seed'],r['condition'],r['image']) for r in rows if r['label']=='1' and r[base]=='1' and r['JOINT203']=='0'};actual={(r['class_name'],r['seed'],r['condition'],r['image']) for r in losses if r['baseline']==base};assert expected==actual;testchecks+=len(expected)
 for folder in ('normal01','evaluation01'):
  for name,h in read(B/folder/'receipt.json')['artifacts'].items():assert sha(B/folder/name)==h
 historical=0
 for path,file,key in [(OUT,'delivery_receipt.json','sha256'),(ROOT/'research/outputs/course_p3_brightness_probe_v1','delivery_receipt.json','artifacts'),(ROOT/'research/outputs/course_p3_ea_mechanism_v1','delivery_receipt.json','artifacts')]:
  for name,h in read(path/file)[key].items():assert sha(path/name)==h;historical+=1
 save(B/'audit.json',dict(status='PASS',normal_model_and_threshold_checks=checks,test_score_decision_small_defect_checks=testchecks,unchanged_historical_hashes=historical,source_sha256=sha(Path(__file__)),scope='Independent scalar-loop arithmetic and frozen component accounting, not new map inference'))
 print(checks,testchecks,historical,'PASS')
if __name__=='__main__':main()
