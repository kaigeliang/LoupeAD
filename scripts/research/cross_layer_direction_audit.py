import csv,json,hashlib,collections,pathlib
root=pathlib.Path('research/outputs'); out=root/'research_direction_audit_v2'; a=root/'cross_layer_evidence_audit_v1/b2_attempt01'; b=root/'cross_layer_seed_stability_v1/scoring_attempt01'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for d,seal,n in [(a,'b2_evaluation_seal.json','b2_paired_changes.csv'),(b,'evaluation_seal.json','paired.csv')]:
 assert sha(d/n)==json.loads((d/seal).read_text())['files'][n]
rows={}
for seed,path in [(0,a/'b2_paired_changes.csv'),(-1,b/'paired.csv')]:
 for r in csv.DictReader(path.open(newline='')):
  if r['layer'] not in ('9','12'):continue
  z=int(r['seed']) if seed<0 else seed;k=(z,r['dataset'],r['class_name'],r['image'],int(r['layer']));assert k not in rows;rows[k]=r
assert len(rows)==3*379*2
outrows=[]
for layer in (9,12):
 for dataset,cat in [('visa','candle'),('visa','pcb1'),('mvtec_ad','capsule'),('mvtec_ad','carpet')]:
  keys=[k for k in rows if k[0]==0 and k[1]==dataset and k[2]==cat and k[4]==layer]
  for seed in (1,2):
   flip=collections.Counter();ex=collections.Counter()
   for _,d,c,img,l in keys:
    x=rows[(0,d,c,img,l)];y=rows[(seed,d,c,img,l)];assert x['label']==y['label'];s0=float(x['score']);s1=float(y['score']);t0=float(x['threshold']);t1=float(y['threshold']);p00=int(s0>t0);p11=int(s1>t1);p10=int(s1>t0);p01=int(s0>t1);assert p00==int(x['pred']) and p11==int(y['pred']);label=int(x['label']);flip[(label,p00,p11)]+=1
    if p00!=p11:
     A=p10==p11;B=p01==p11;ex['flipped']+=1;ex['score_only_sufficient']+=A;ex['threshold_only_sufficient']+=B;ex['both_sufficient']+=A and B;ex['neither_sufficient']+=not A and not B
   key=keys[0];x=rows[key];y=rows[(seed,*key[1:])]
   outrows.append(dict(dataset=dataset,class_name=cat,layer=layer,seed=seed,n=len(keys),threshold0=float(x['threshold']),threshold_new=float(y['threshold']),normal_0_to_1=flip[(0,0,1)],normal_1_to_0=flip[(0,1,0)],anomaly_0_to_1=flip[(1,0,1)],anomaly_1_to_0=flip[(1,1,0)],**{k:ex[k] for k in ['flipped','score_only_sufficient','threshold_only_sufficient','both_sufficient','neither_sufficient']}))
with (out/'score_threshold_crossings.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=outrows[0]);w.writeheader();w.writerows(outrows)
receipt={'status':'POSTHOC_DESCRIPTIVE_SELF_CHECKED','input_b2_paired_sha256':sha(a/'b2_paired_changes.csv'),'input_seed_paired_sha256':sha(b/'paired.csv'),'output_sha256':sha(out/'score_threshold_crossings.csv'),'n_seed_image_layer':len(rows),'groups':len(outrows),'comparison':'seed0 vs seed1/2, per class and layer on identical test images','rule':'p_ab = int(score_seed_a > threshold_seed_b); score_only_sufficient = p10==p11 and threshold_only_sufficient = p01==p11 for cases p00!=p11; both can hold, neither can hold','scope':'crossed thresholds are diagnostic counterfactuals with mismatched reference score distributions; counts are non-exclusive, not additive, not causal effects; no thresholds or method selected','code_sha256':sha(pathlib.Path(__file__))}
(out/'analysis_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
