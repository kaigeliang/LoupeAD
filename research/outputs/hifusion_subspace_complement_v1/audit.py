#!/usr/bin/env python3
"""Scalar independent recomputation of paired confusion and cross-fit counts."""
import csv,gzip,hashlib,json,math,pathlib
R=pathlib.Path(__file__).resolve().parent;P=R.parent/'subspacead_matched_v1';E=R.parent/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def q(a,p):
 v=sorted(a);idx=(len(v)-1)*p;i=int(idx);j=min(i+1,len(v)-1);return v[i]+(idx-i)*(v[j]-v[i])
x=json.loads((R/'results.json').read_text());assert len(x['cells'])==72 and len(x['decisions_fixed_5fp'])==6486
frozen={}
for group in ('original','added'):
 with gzip.open(E/group/'test_scores.json.gz','rt') as f:frozen.update(json.load(f))
for (c,seed) in sorted({(z['class'],z['seed']) for z in x['cells']}):
 source=P/'completed'/f'seed_{seed}'/c/'scores.csv';assert sha(source)==x['score_hashes'][f'{c}/{seed}'];d=frozen[c];mapping={(pathlib.Path(k).name,int('/Anomaly/' in k)):v for k,v in zip(d['images'],d['seeds'][str(seed)]['HiFusion'])}
 with source.open(newline='') as f: csvrows=list(csv.DictReader(f))
 rows=[{'id':c+'/'+('anomaly/' if int(a['label']) else 'normal/')+pathlib.Path(a['path']).name,'y':int(a['label']),'h':float(mapping[(pathlib.Path(a['path']).name,int(a['label']))]),'s':float(a['score'])} for a in csvrows]
 assert len(rows)==len(mapping)==len({z['id'] for z in rows})
 comp=next(z for z in json.loads((P/'comparison_complete.json').read_text())['rows'] if z['category']==c and z['seed']==seed)
 expected={z['id']:z for z in x['decisions_fixed_5fp'] if z['class']==c and z['seed']==seed};assert len(expected)==len(rows)
 for item in rows:
  got=expected[item['id']];assert got['label']==item['y'] and got['hi']==(item['h']>comp['hifusion']['threshold']) and got['sub']==(item['s']>comp['subspacead']['threshold'])
 norm=sorted((a for a in rows if not a['y']),key=lambda i:hashlib.sha256(('normal-crossfit-v1|'+i['id']).encode()).hexdigest());ab=[a for a in rows if a['y']];halves=[norm[::2],norm[1::2]]
 for fold in (0,1):
  cell=next(z for z in x['cells'] if (z['class'],z['seed'],z['fold'])==(c,seed,fold));cal=halves[fold];hold=halves[1-fold];params={}
  for arm in ('h','s'):
   vals=[i[arm] for i in cal];params[arm]=(q(vals,.5),q(vals,.75)-q(vals,.25));assert all(math.isclose(a,b,abs_tol=1e-10) for a,b in zip(params[arm],cell['params'][arm]))
  def scores(i):
   h=(i['h']-params['h'][0])/params['h'][1];s=(i['s']-params['s'][0])/params['s'][1];return {'hi':h,'sub':s,'mean_z':(h+s)/2,'max_z':max(h,s)}
  rank=min(len(cal),math.ceil(.95*(len(cal)+1)));assert rank==cell['rank_1based'];threshold={arm:sorted(scores(i)[arm] for i in cal)[rank-1] for arm in ('hi','sub','mean_z','max_z')}
  assert all(math.isclose(threshold[a],cell['thresholds'][a],abs_tol=1e-10) for a in threshold)
  counts={a:{'TP':0,'FP':0,'TN':0,'FN':0} for a in ('hi','sub','or','and','mean_z','max_z')}
  for item in hold+ab:
   values=scores(item);hi=values['hi']>threshold['hi'];sub=values['sub']>threshold['sub'];v={'hi':hi,'sub':sub,'or':hi or sub,'and':hi and sub,'mean_z':values['mean_z']>threshold['mean_z'],'max_z':values['max_z']>threshold['max_z']}
   for a,pred in v.items():counts[a][('TP' if pred else 'FN') if item['y'] else ('FP' if pred else 'TN')]+=1
  assert counts==cell['counts']
oracle=json.loads((R/'oracle_diagnostic.json').read_text())['cells'];assert len(oracle)==36
for cell in oracle:
 c=cell['class'];seed=cell['seed'];old=frozen[c];mapping={(pathlib.Path(k).name,int('/Anomaly/' in k)):v for k,v in zip(old['images'],old['seeds'][str(seed)]['HiFusion'])}
 with (P/'completed'/f'seed_{seed}'/c/'scores.csv').open(newline='') as f:rr=list(csv.DictReader(f))
 values=[(int(z['label']),float(mapping[(pathlib.Path(z['path']).name,int(z['label']))]),float(z['score'])) for z in rr]; hn=[h for y,h,s in values if not y]; sn=[s for y,h,s in values if not y]; hmed=q(hn,.5); smed=q(sn,.5); hiqr=q(hn,.75)-q(hn,.25);siqr=q(sn,.75)-q(sn,.25)
 for arm in ('hi','sub','mean_z','max_z'):
  vals=[]
  for y,h,s in values:
   hz=(h-hmed)/hiqr;sz=(s-smed)/siqr;val={'hi':h,'sub':s,'mean_z':(hz+sz)/2,'max_z':max(hz,sz)}[arm];vals.append((y,val))
  neg=sorted((v for y,v in vals if not y),reverse=True);assert neg[4]!=neg[5];t=(neg[4]+neg[5])/2;assert cell['arms'][arm]=={'TP':sum(v>t for y,v in vals if y),'FP':sum(v>t for y,v in vals if not y)}
report={'status':'PASS','scope':'36 source files and identities, 72 half-split calibration cells, 432 arm confusion tables plus 144 oracle arm counts independently recomputed with standard-library scalar quantiles; no neural forward or map recomputation','cells':72,'arms':432,'oracle_cells':36,'oracle_arms':144,'results_sha256':sha(R/'results.json')}
(R/'audit_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
