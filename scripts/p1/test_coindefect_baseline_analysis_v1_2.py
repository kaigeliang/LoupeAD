"""Analytical tests with invented scores, not CoinDefect6k data."""
import copy
from analyze_coindefect_baseline_v1_2 import auc,summarize,ARMS,SEEDS
assert auc([0,1],[1,2])==.875
samples=[(f'fit-{i}','normal_fit',None,0.4) for i in range(32)]+[(f'cal-{i}','normal_calibration',None,.5) for i in range(32)]+[(f'good-{i}','query_good',None,.6 if i<26 else .2) for i in range(260)]
j=0
for defect,n in (('Different_pressures',139),('7_partially_erased',35),('Building_partially_erased',16),('Star_partially_erased',14)):
 for i in range(n):samples.append((f'bad-{j}','query_bad',defect,.6 if j%2 else .4));j+=1
rows=[]
for seed in SEEDS:
 for arm in ARMS:
  for im,role,defect,score in samples:
   if arm=='rotation_two' and role=='query_good' and score>.5:score=.3
   rows.append({'image':im,'role':role,'defect_type':defect,'score':score,'seed':seed,'arm':arm})
x=summarize(rows)
for seed in SEEDS:
 m=x['metrics'][str(seed)]['rotation_single'];assert m['threshold']==.5 and m['fp']==26 and m['fn']==102 and abs(m['fpr']-.1)<1e-12 and abs(m['recall']-.5)<1e-12
 assert x['metrics'][str(seed)]['rotation_two']['fp']==0
 assert x['paired_query_decision_transitions'][str(seed)]['rotation_two']=={'query_good_1_to_0':26}
y=copy.deepcopy(rows);y[0]['score']=float('nan')
try:summarize(y)
except ValueError:pass
else:raise AssertionError('nonfinite must fail')
z=copy.deepcopy(rows);z[-1]=z[0]
try:summarize(z)
except ValueError:pass
else:raise AssertionError('duplicate must fail')
print('BASELINE_ANALYSIS_FIXTURE_PASS: ties, fixed threshold, per-role counts, paired transitions and invalid rows')
