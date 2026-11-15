#!/usr/bin/env python3
"""Paired decision audit and fixed fusion candidates; historical exposed test only."""
import bisect,csv,gzip,hashlib,json,math,pathlib,statistics
import numpy as np
R=pathlib.Path(__file__).resolve().parent; P=R.parent/'subspacead_matched_v1'; E=R.parent/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1'; S=(17,29,43); ARMS=('hi','sub','or','and','mean_z','max_z')
def load(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
frozen={}
for cohort in ('original','added'):
 with gzip.open(E/cohort/'test_scores.json.gz','rt') as f:frozen.update(json.load(f))
comparisons=load(P/'comparison_complete.json')['rows']; assert len(comparisons)==36
results=[];decisions=[];score_hashes={}
for z in comparisons:
 c=z['category'];seed=z['seed'];o=frozen[c];ids=[(pathlib.Path(p).name,int('/Anomaly/' in p)) for p in o['images']];assert len(ids)==len(set(ids));hi=dict(zip(ids,o['seeds'][str(seed)]['HiFusion']))
 file=P/'completed'/f'seed_{seed}'/c/'scores.csv';score_hashes[f'{c}/{seed}']=sha(file)
 with file.open(newline='') as f: sub=list(csv.DictReader(f))
 items=[]
 for a in sub:
  k=(pathlib.Path(a['path']).name,int(a['label']));assert k in hi
  items.append({'id':c+'/'+('anomaly/' if k[1] else 'normal/')+k[0],'y':k[1],'h':float(hi[k]),'s':float(a['score'])})
 assert len(items)==len(hi)==len({i['id'] for i in items})
 ht=z['hifusion']['threshold'];st=z['subspacead']['threshold'];
 for i in items:
  h=i['h']>ht;s=i['s']>st;decisions.append({'class':c,'seed':seed,'id':i['id'],'label':i['y'],'hi':h,'sub':s})
 # Per-category stable random half-split of normal source images. Both directions;
 # anomaly predictions repeat across folds. Test labels identify normal pool.
 normal=sorted([i for i in items if not i['y']],key=lambda i:hashlib.sha256(('normal-crossfit-v1|'+i['id']).encode()).hexdigest());abnormal=[i for i in items if i['y']]
 halves=[normal[::2],normal[1::2]]; assert abs(len(halves[0])-len(halves[1]))<=1
 for fold in range(2):
  cal=halves[fold];hold=halves[1-fold];params={}
  for arm in ('h','s'):
   q=np.quantile([i[arm] for i in cal],[.25,.5,.75]);iqr=float(q[2]-q[0]);assert iqr>1e-12;params[arm]=(float(q[1]),iqr)
  def score(i):
   h=(i['h']-params['h'][0])/params['h'][1];s=(i['s']-params['s'][0])/params['s'][1];return {'hi':h,'sub':s,'mean_z':(h+s)/2,'max_z':max(h,s)}
  sc=[score(i) for i in cal];n=len(cal);rank=min(n,math.ceil(.95*(n+1)));thresholds={a:sorted(v[a] for v in sc)[rank-1] for a in ('hi','sub','mean_z','max_z')}
  def classify(i):
   v=score(i);hi=v['hi']>thresholds['hi'];sub=v['sub']>thresholds['sub'];return {'hi':hi,'sub':sub,'or':hi or sub,'and':hi and sub,'mean_z':v['mean_z']>thresholds['mean_z'],'max_z':v['max_z']>thresholds['max_z']}
  counts={a:{'TP':0,'FP':0,'TN':0,'FN':0} for a in ARMS};trans={a:{'lost_tp_vs_hi':0,'gained_tp_vs_hi':0,'new_fp_vs_hi':0,'removed_fp_vs_hi':0} for a in ARMS}
  for i in hold+abnormal:
   pred=classify(i);y=i['y'];h=pred['hi']
   for a in ARMS:
    v=pred[a];counts[a][('TP' if v else 'FN') if y else ('FP' if v else 'TN')]+=1
    if y and h and not v:trans[a]['lost_tp_vs_hi']+=1
    if y and not h and v:trans[a]['gained_tp_vs_hi']+=1
    if not y and not h and v:trans[a]['new_fp_vs_hi']+=1
    if not y and h and not v:trans[a]['removed_fp_vs_hi']+=1
  results.append({'class':c,'seed':seed,'fold':fold,'cal_count':len(cal),'heldout_normal_count':len(hold),'anomaly_count':len(abnormal),'rank_1based':rank,'params':params,'thresholds':thresholds,'counts':counts,'transitions':trans})
assert len(results)==72 and len(decisions)==2162*3
summary={}
for a in ARMS:
 r=[x['counts'][a] for x in results];t=[x['transitions'][a] for x in results]
 summary[a]={'macro_fpr':statistics.mean(v['FP']/(v['FP']+v['TN']) for v in r),'macro_recall':statistics.mean(v['TP']/(v['TP']+v['FN']) for v in r),'counts':{k:sum(v[k] for v in r) for k in ('TP','FN','FP','TN')},'transitions':{k:sum(v[k] for v in t) for k in t[0]}}
(R/'results.json').write_text(json.dumps({'scope':'posthoc historically exposed VisA12 clean; test normals split into calibration and heldout halves; not independent confirmation, anomaly decisions repeated twice per seed; no new inference','arms':ARMS,'score_hashes':score_hashes,'cells':results,'summary':summary,'decisions_fixed_5fp':decisions,'input_hashes':{str(p.relative_to(R.parent.parent.parent)):sha(p) for p in [P/'comparison_complete.json',E/'original/test_scores.json.gz',E/'added/test_scores.json.gz']}},indent=2)+'\n')
print(json.dumps(summary,indent=2))
