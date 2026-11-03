"""Apply fixed calibration and image-level summaries to complete baseline scores."""
import argparse,collections,json,math
from pathlib import Path
from common import ROOT,save_json,sha256
P=ROOT/'research/outputs/coindefect_baseline_v1_3/protocol.json'
ARMS=('identity_single','rotation_single','rotation_two','rotation_four');SEEDS=(17,29,43)

def auc(good,bad):
 if not good or not bad:raise ValueError('EMPTY_AUC')
 return sum(1 if y>x else .5 if y==x else 0 for x in good for y in bad)/(len(good)*len(bad))

def summarize(rows):
 if len(rows)!=6336:raise ValueError('ROW_COUNT')
 grouped=collections.defaultdict(list);seen=set()
 for r in rows:
  key=(r['image'],r['seed'],r['arm'])
  if key in seen or r['seed'] not in SEEDS or r['arm'] not in ARMS or not math.isfinite(r['score']):raise ValueError('INVALID_OR_DUPLICATE_ROW')
  seen.add(key);grouped[r['seed'],r['arm']].append(r)
 result={};decisions={}
 for seed in SEEDS:
  result[str(seed)]={}
  for arm in ARMS:
   group=grouped[seed,arm];roles=collections.Counter(x['role'] for x in group)
   if roles!={'normal_fit':32,'normal_calibration':32,'query_good':260,'query_bad':204}:raise ValueError('ROLE_COUNTS')
   threshold=max(x['score'] for x in group if x['role']=='normal_calibration');good=[x for x in group if x['role']=='query_good'];bad=[x for x in group if x['role']=='query_bad'];types=collections.Counter(x['defect_type'] for x in bad)
   if dict(types)!={'Different_pressures':139,'7_partially_erased':35,'Building_partially_erased':16,'Star_partially_erased':14}:raise ValueError('DEFECT_COUNTS')
   fp=sum(x['score']>threshold for x in good);fn=sum(x['score']<=threshold for x in bad);bytype={t:{'count':n,'misses':sum(x['defect_type']==t and x['score']<=threshold for x in bad)} for t,n in sorted(types.items())}
   result[str(seed)][arm]={'threshold':threshold,'threshold_rule':'maximum of 32 disjoint calibration normals; strict greater-than','fp':fp,'normal_count':len(good),'fpr':fp/len(good),'fn':fn,'anomaly_count':len(bad),'recall':1-fn/len(bad),'image_auroc':auc([x['score'] for x in good],[x['score'] for x in bad]),'defect_type':bytype}
   decisions[seed,arm]={x['image']:(x['role'],x['score']>threshold) for x in good+bad}
 comparisons={}
 for seed in SEEDS:
  comparisons[str(seed)]={}
  for candidate in ('rotation_two','rotation_four'):
   baseline=decisions[seed,'rotation_single'];other=decisions[seed,candidate]
   if set(baseline)!=set(other):raise ValueError('QUERY_ID_MISMATCH')
   transitions=collections.Counter()
   for im,(role,b) in baseline.items():
    role2,c=other[im]
    if role!=role2:raise ValueError('LABEL_MISMATCH')
    if b!=c:transitions[role+('_0_to_1' if c else '_1_to_0')]+=1
   comparisons[str(seed)][candidate]=dict(transitions)
 return {'metrics':result,'paired_query_decision_transitions':comparisons}

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('output',type=Path);a=p.parse_args();protocol=json.loads(P.read_text())
 if sha256(__file__)!=protocol['analyzer_sha256']:raise ValueError('ANALYZER_HASH')
 data=json.loads(a.raw.read_text())
 if data['status']!='BASELINE_SCORES_ONLY' or data['forward_images']!=2208 or data['protocol_sha256']!=sha256(P) or len(data['parity'])!=15 or any(x['max_abs']>2e-5 for x in data['parity']):raise ValueError('INCOMPLETE_OR_PARITY_FAILURE')
 result=summarize(data['rows']);result.update({'status':'DEVELOPMENT_BASELINES_ONLY','raw_sha256':sha256(a.raw),'protocol_sha256':sha256(P),'interpretation':'Descriptive development scores on one dataset family. Image-level only; all three seeds reuse queries and no independent confirmation, localization result, novelty claim or deployment FPR guarantee follows.'});save_json(a.output,result)
if __name__=='__main__':main()
