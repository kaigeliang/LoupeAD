#!/usr/bin/env python3
"""Recheck 36 saved SubspaceAD predictions against the frozen HiFusion rows."""
import csv,gzip,json,math,pathlib
R=pathlib.Path(__file__).resolve().parent;E=R.parent/'p3_crop_boundary_v1/evidence/visa12_hifusion_v1'; frozen={}
for c in ('original','added'):
 with gzip.open(E/c/'test_scores.json.gz','rt') as f:frozen.update(json.load(f))
results=json.loads((R/'comparison_complete.json').read_text())['rows'];assert len(results)==36 and len({(r['category'],r['seed']) for r in results})==36
for z in results:
 c=z['category'];seed=z['seed'];d=R/'completed'/f'seed_{seed}'/c
 with (d/'scores.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 old=frozen[c];keys=[(pathlib.Path(x).name,int('/Anomaly/' in x)) for x in old['images']];assert len(keys)==len(set(keys));h=dict(zip(keys,old['seeds'][str(seed)]['HiFusion']))
 items=[((pathlib.Path(x['path']).name,int(x['label'])),float(x['score'])) for x in rows];assert len(items)==len({k for k,v in items}) and set(k for k,v in items)==set(h)
 for method,vals in (('subspacead',[(k[1],v) for k,v in items]),('hifusion',[(k[1],h[k]) for k,v in items])):
  pos=[v for y,v in vals if y];neg=sorted((v for y,v in vals if not y),reverse=True);assert len(neg)>5 and neg[4]!=neg[5];t=(neg[4]+neg[5])/2;auc=sum((x>y)+.5*(x==y) for x in pos for y in neg)/(len(pos)*len(neg));expected=z[method]
  assert math.isclose(auc,expected['auroc'],abs_tol=1e-12) and t==expected['threshold'] and sum(v>t for v in pos)==expected['tp'] and sum(v>t for v in neg)==expected['fp']==5
 with (d/'benchmark_results.csv').open(newline='') as f:m=list(csv.DictReader(f))
 assert len(m)==1 and abs(float(m[0]['Image AUROC'])-z['subspacead']['auroc'])<=.000051
print('PASS: 36 matched category-seed cells, identities, AUROC, thresholds and TP/FP')
