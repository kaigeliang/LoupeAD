import json,pathlib,csv,gzip,statistics,numpy as np
R=pathlib.Path(__file__).resolve().parent.parent;P=R/'subspacead_matched_v1';E=R/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1'; f={}
for g in ('original','added'):
 with gzip.open(E/g/'test_scores.json.gz','rt') as z:f.update(json.load(z))
rows=[]
for cell in json.load(open(P/'comparison_complete.json'))['rows']:
 c=cell['category'];seed=cell['seed'];old=f[c];ids=[(pathlib.Path(p).name,int('/Anomaly/' in p)) for p in old['images']];h=dict(zip(ids,old['seeds'][str(seed)]['HiFusion']))
 with (P/'completed'/f'seed_{seed}'/c/'scores.csv').open() as q:sub=list(csv.DictReader(q))
 y=np.array([int(a['label']) for a in sub]);hs=np.array([h[(pathlib.Path(a['path']).name,int(a['label']))] for a in sub]);ss=np.array([float(a['score']) for a in sub]);hz=(hs-np.median(hs[y==0]))/(np.quantile(hs[y==0],.75)-np.quantile(hs[y==0],.25));sz=(ss-np.median(ss[y==0]))/(np.quantile(ss[y==0],.75)-np.quantile(ss[y==0],.25));res={}
 for name,score in {'hi':hs,'sub':ss,'mean_z':(hz+sz)/2,'max_z':np.maximum(hz,sz)}.items():
  n=sorted(score[y==0],reverse=True);assert n[4]!=n[5],(c,seed,name);t=(n[4]+n[5])/2;pred=score>t;res[name]={'TP':int(pred[y==1].sum()),'FP':int(pred[y==0].sum())}
 rows.append({'class':c,'seed':seed,'arms':res})
(R/'hifusion_subspace_complement_v1'/'oracle_diagnostic.json').write_text(json.dumps({'scope':'test-normal fitted normalization and fixed FP threshold; optimistic retrospective sensitivity, not calibration or confirmation','cells':rows},indent=2)+'\n')
for seed in (17,29,43):
 rr=[x for x in rows if x['seed']==seed];print(seed,[(arm,sum(x['arms'][arm]['TP'] for x in rr),sum(x['arms'][arm]['FP'] for x in rr)) for arm in ('hi','sub','mean_z','max_z')])
for c in sorted(f):
 a=[x for x in rows if x['class']==c];print(c,*(round(statistics.mean(x['arms'][m]['TP'] for x in a),2) for m in ('hi','sub','mean_z','max_z')))
