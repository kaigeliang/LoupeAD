"""Independent replay of sealed development maps and metrics; no images or model."""
import argparse, hashlib, json, math
from collections import Counter
from pathlib import Path
import numpy as np

TOL=1e-12
ARMS=['tta_only','tta_null','tta_random','tta_rowspace','tta_rgb','tta_wrong_null','null_only']
AUX=['null','random','rowspace','rgb','wrong_null']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def metric(y,x):
 y=np.asarray(y,dtype=int);x=np.asarray(x,dtype=float);pos=x[y==1];neg=x[y==0]
 if not len(pos) or not len(neg):raise ValueError('MISSING_LABEL')
 auc=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
 order=np.argsort(-x,kind='stable'); ys=y[order]; xs=x[order]; tp=fp=0; ap=0.
 for val in np.unique(xs)[::-1]:
  mask=xs==val; t=int(ys[mask].sum()); n=int(mask.sum()); tp+=t; fp+=n-t; ap+=(t/len(pos))*(tp/(tp+fp))
 return auc,float(ap)
def selftest():
 for y,x,a,p in [([0,1],[0,1],1,1),([0,1],[1,0],0,.5),([0,1],[1,1],.5,.5),([1,0,1,0],[2,2,1,0],.625,7/12)]:
  v=metric(y,x)
  if max(abs(v[0]-a),abs(v[1]-p))>TOL:raise ValueError(('SELFTEST',v,a,p))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',required=True);ap.add_argument('--protocol',required=True);ap.add_argument('--output',required=True); args=ap.parse_args(); out=Path(args.output)
 if out.exists():raise ValueError('OUTPUT_EXISTS')
 selftest(); root=Path(args.run_dir);p=read(args.protocol);seal=read(root/'score_seal.json');receipt=read(root/'receipt.json')
 if receipt.get('model_forwards')!=271 or receipt.get('training_updates')!=0 or receipt.get('gt_masks_read')!=0:raise ValueError('RECEIPT_CLAIMS_MISMATCH')
 if p['status']!='FROZEN' or seal['protocol_sha256']!=sha(args.protocol) or receipt['protocol_sha256']!=sha(args.protocol) or seal['script_sha256']!=p['script_sha256'] or receipt['script_sha256']!=p['script_sha256'] or receipt['score_seal_sha256']!=sha(root/'score_seal.json'):raise ValueError('SEAL_METADATA')
 for name in ['grids.npz','raw_aux.json','normalization.json','scores.json']:
  if sha(root/name)!=seal['files'][name]:raise ValueError('SEAL_HASH '+name)
 if 'grids_sha256' in receipt and receipt['grids_sha256']!=seal['files']['grids.npz']:raise ValueError('RECEIPT_GRID_HASH')
 checks=receipt['nn_faiss_parity']; old=receipt['old_anchor_checks']; prep=receipt['preprocess_parity']
 if len(checks)!=12 or len({(r['class'],r['seed']) for r in checks})!=12 or any(not math.isfinite(r['max_abs']) or r['max_abs']>2e-5 or r['index_mismatches']<0 or not math.isfinite(r['max_null_anchor_score_difference']) for r in checks):raise ValueError('FAISS_PARITY_RECEIPT')
 if len(old)!=8 or any(not math.isfinite(r['absolute_error']) or r['absolute_error']>1e-10 for r in old):raise ValueError('OLD_ANCHOR_RECEIPT')
 if len(prep)!=4 or any(not math.isfinite(r['max_abs']) or r['max_abs']>1e-6 for r in prep):raise ValueError('PREPROCESS_PARITY_RECEIPT')
 for name,src in p['sources'].items():
  if sha(src['path'])!=src['sha256'] or receipt['source_hashes'][name]!=src['sha256']:raise ValueError('SOURCE_HASH '+name)
 npth=p['sources']['normal_protocol']['path'];normal=read(npth);selection_path=normal['sources']['selection']['path']
 if sha(selection_path)!=normal['sources']['selection']['sha256']:raise ValueError('SELECTION_HASH')
 sel=read(selection_path); labels=read(root/'evaluation_labels.json');expected={}
 for c in sel['classes']:
  if c not in ['capsules','cashew','macaroni1','pcb1']:continue
  for label in ['normal','anomaly']:
   for path in sel['classes'][c]['queries'][label]:expected[c,path]=label
 actual={(r['class'],r['image']):r['label'] for r in labels}
 if len(labels)!=96 or actual!=expected:raise ValueError('LABEL_MISMATCH')
 raw=read(root/'raw_aux.json'); norms=read(root/'normalization.json');saved=read(root/'scores.json');met=read(root/'metrics.json');trans=read(root/'transitions.json')
 tta={}
 for row in read(p['sources']['tta_scores']['path']):
  if row['arm']!='rotation' or row['k']!=4:continue
  key=(row['class_name'],row['seed'],row['image'])
  if key in tta:raise ValueError('DUPLICATE_TTA_SOURCE')
  tta[key]=row
 if len(raw)!=672 or len(saved)!=4704 or len(norms)!=12 or len(met)!=84 or len(trans)!=576:raise ValueError('COUNTS')
 maxerr={'grid':0.,'normalization':0.,'score':0.,'metric':0.}
 def check(a,b,field):
  e=abs(float(a)-float(b));maxerr[field]=max(maxerr[field],e)
  if not math.isfinite(e) or e>TOL:raise ValueError('MISMATCH '+field+' '+str(e))
 keys=set(); ids=set()
 with np.load(root/'grids.npz',allow_pickle=False) as grids:
  for r in raw:
   key=(r['class'],r['seed'],r['image']);rid=r['id']
   if key in keys or rid in ids:raise ValueError('DUPLICATE_RAW')
   keys.add(key);ids.add(rid)
   if key not in tta or not math.isfinite(tta[key]['score']) or abs(float(r['tta'])-float(tta[key]['score']))>TOL or tta[key]['role']!=('calibration' if r['role'] in ('fit','cal') else 'development_query'):raise ValueError('TTA_SOURCE_MISMATCH')
   h,w=r['grid'];n=h*w;keep=grids[rid+'_keep'];idx=grids[rid+'_nn_index'];dist=grids[rid+'_distance']
   if keep.dtype!=np.bool_ or keep.shape!=(n,) or not keep.any() or idx.shape!=(n,) or not np.issubdtype(idx.dtype,np.integer) or dist.shape!=(n,) or not np.isfinite(dist).all() or (dist<0).any():raise ValueError('GRID_FORMAT')
   offset=0;blocks=r['bank_blocks'];refs=sel['classes'][r['class']]['references'][str(r['seed'])]['4']
   if [b['path'] for b in blocks]!=refs:raise ValueError('BANK_REFERENCE')
   for b in blocks:
    if b['offset']!=offset or b['count']!=b['grid'][0]*b['grid'][1] or b['count']<=0:raise ValueError('BANK_LAYOUT')
    offset+=b['count']
   if np.any(idx<0) or np.any(idx>=offset):raise ValueError('INDEX_RANGE')
   for arm in AUX:
    a=grids[rid+'_'+arm]
    if a.shape!=(n,) or not np.isfinite(a).all() or (a<0).any():raise ValueError('AUX_GRID')
    z=np.where(keep,a,0.);k=int(n*.01);v=float(np.max(z) if k==0 else np.sum(np.sort(z)[-k:][::-1],dtype=np.float64)/k);check(v,r[arm],'grid')
 scores={(r['class'],r['seed'],r['image'],r['arm']):r for r in saved}; normindex={(r['class'],r['seed']):r for r in norms}
 if len(scores)!=4704 or len(normindex)!=12:raise ValueError('DUPLICATE_SCORE')
 rebuilt={};calcmetrics={};calctrans={}
 for c in ['capsules','cashew','macaroni1','pcb1']:
  for seed in [17,29,43]:
   group=[r for r in raw if r['class']==c and r['seed']==seed];fit=[r for r in group if r['role']=='fit'];cal=[r for r in group if r['role']=='cal'];query=[r for r in group if r['role']=='query']
   if (len(fit),len(cal),len(query))!=(16,16,24):raise ValueError('ROLE_COUNTS')
   spec=sel['classes'][c]; ordered=sorted(spec['calibration'],key=lambda x:hashlib.sha256(x.encode()).hexdigest())
   if {r['image'] for r in fit}!=set(ordered[:16]) or {r['image'] for r in cal}!=set(ordered[16:]) or {r['image'] for r in query}!={path for (cls,path) in expected if cls==c}:raise ValueError('ROLE_IDENTITIES')
   norm={}
   for k in ['tta']+AUX:
    v=np.array([r[k] for r in fit]); med=float(np.median(v));iqr=float(np.percentile(v,75,method='linear')-np.percentile(v,25,method='linear'))
    if iqr<=0 or not np.isfinite(iqr):raise ValueError('BAD_IQR')
    norm[k]=(med,iqr);check(med,normindex[c,seed]['normalization'][k]['median'],'normalization');check(iqr,normindex[c,seed]['normalization'][k]['iqr'],'normalization')
   def score(r,arm):
    z=lambda k:(r[k]-norm[k][0])/norm[k][1]
    return z('tta') if arm=='tta_only' else z('null') if arm=='null_only' else max(z('tta'),z(arm[4:]))
   for arm in ARMS:
    threshold=max(score(r,arm) for r in cal);check(threshold,normindex[c,seed]['thresholds'][arm],'normalization')
    for r in group:
     key=(c,seed,r['image'],arm);v=score(r,arm);check(v,scores[key]['score'],'score');check(threshold,scores[key]['threshold'],'score')
     if scores[key]['role']!=r['role']:raise ValueError('SCORE_ROLE')
     rebuilt[key]=(v,threshold)
    y=[int(actual[c,r['image']]=='anomaly') for r in query];xs=[rebuilt[c,seed,r['image'],arm][0] for r in query];pred=[x>threshold for x in xs]; auc,apv=metric(y,xs);fp=sum(t and not l for t,l in zip(pred,y));fn=sum(not t and l for t,l in zip(pred,y));calcmetrics[c,seed,arm]={'auroc':auc,'average_precision':apv,'fp':fp,'fn':fn,'recall':(12-fn)/12,'fpr':fp/12}
   for arm in ARMS[1:]:
    counts=Counter((actual[c,r['image']],rebuilt[c,seed,r['image'],'tta_only'][0]>rebuilt[c,seed,r['image'],'tta_only'][1],rebuilt[c,seed,r['image'],arm][0]>rebuilt[c,seed,r['image'],arm][1]) for r in query)
    for label in ['normal','anomaly']:
     for baseline in [False,True]:
      for candidate in [False,True]:calctrans[c,seed,arm,label,baseline,candidate]=counts[label,baseline,candidate]
 for r in met:
  k=(r['class'],r['seed'],r['arm'])
  for name,v in calcmetrics[k].items():check(v,r[name],'metric')
 if len({(r['class'],r['seed'],r['arm']) for r in met})!=84:raise ValueError('DUPLICATE_METRICS')
 seen=set()
 for r in trans:
  k=(r['class'],r['seed'],r['arm'],r['label'],r['tta_positive'],r['arm_positive'])
  if k in seen or calctrans[k]!=r['count']:raise ValueError('TRANSITION_MISMATCH')
  seen.add(k)
 if len(seen)!=576:raise ValueError('TRANSITION_COUNT')
 def aggregate(arm):
  rows=[v for (c,s,a),v in calcmetrics.items() if a==arm]
  return {'auroc':sum(r['auroc'] for r in rows)/12,'average_precision':sum(r['average_precision'] for r in rows)/12,'fp':sum(r['fp'] for r in rows)/3,'fn':sum(r['fn'] for r in rows)/3}
 ag={a:aggregate(a) for a in ARMS};b=ag['tta_only'];n=ag['tta_null'];controls=p['controls'];bestauc=max(ag[a]['auroc'] for a in controls);besterr=min(ag[a]['fp']+ag[a]['fn'] for a in controls)
 seed_auc=sum(sum(calcmetrics[c,s,'tta_null']['auroc']-calcmetrics[c,s,'tta_only']['auroc'] for c in ['capsules','cashew','macaroni1','pcb1'])>0 for s in [17,29,43])
 seed_error=sum(sum(calcmetrics[c,s,'tta_null']['fp']+calcmetrics[c,s,'tta_null']['fn']-calcmetrics[c,s,'tta_only']['fp']-calcmetrics[c,s,'tta_only']['fn'] for c in ['capsules','cashew','macaroni1','pcb1'])<0 for s in [17,29,43])
 rp=p['screen_decision']['ranking_path'];up=p['screen_decision']['utility_path']
 ranking={'auc_gain':n['auroc']-b['auroc']>=rp['auroc_gain_vs_tta_min'],'ap_loss':n['average_precision']-b['average_precision']>=-rp['ap_loss_vs_tta_max'],'best_control_auc':n['auroc']-bestauc>=rp['auroc_gain_vs_best_control_min'],'fp':n['fp']-b['fp']<=rp['fp_increase_per48_max'],'fn':n['fn']-b['fn']<=rp['fn_increase_per48_max'],'seed_count':seed_auc>=rp['reference_seeds_with_positive_auroc_gain_min']}
 utility={'error_gain':b['fp']+b['fn']-n['fp']-n['fn']>=up['total_fp_fn_reduction_vs_tta_min'],'fp':n['fp']-b['fp']<=up['fp_increase_per48_max'],'fn':n['fn']-b['fn']<=up['fn_increase_per48_max'],'best_control_error':besterr-n['fp']-n['fn']>=up['total_error_reduction_vs_best_control_min'],'auc_loss':n['auroc']-b['auroc']>=-up['auroc_loss_vs_tta_max'],'seed_count':seed_error>=up['reference_seeds_with_lower_total_error_min']}
 result={'status':'SCREEN_SUPPORTED' if all(ranking.values()) or all(utility.values()) else 'SCREEN_CRITERIA_NOT_MET','engineering_gate':'PASS','auditor_sha256':sha(__file__),'protocol_sha256':sha(args.protocol),'score_seal_sha256':sha(root/'score_seal.json'),'grid_hash_binding':'direct' if 'grids_sha256' in receipt else 'receipt seal hash -> sealed grids hash -> file; receipt has no direct grids_sha256', 'receipt_nn_parity':checks,'receipt_old_anchor_checks':old,'receipt_preprocess_parity':prep,'max_abs_error':maxerr,'counts':{'raw_grid_groups':len(raw),'scores':len(saved),'metrics':len(met),'transitions':len(trans),'labels':len(labels)},'aggregates':ag,'ranking_path':ranking,'utility_path':utility,'positive_auc_seed_count':seed_auc,'lower_error_seed_count':seed_error,'limitations':'Saved maps and metadata replay only; not independent image decode, DINO, PCA masks, NN search, RGB projections or collection group. Receipt forward/training/GT claims are producer reports. New seeded auxiliary mask differs potentially from cached TTA mask; identity K4 auxiliary bank differs from eight-angle TTA. Development images repeat across seeds; no confirmation or novelty claim. Nullspace existence does not prove detection benefit.'}
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
 try: main()
 except Exception as exc:
  import sys
  if '--output' in sys.argv and sys.argv.index('--output')+1<len(sys.argv):
   dest=Path(sys.argv[sys.argv.index('--output')+1])
   if not dest.exists():
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps({'status':'AUDIT_FAILED','engineering_gate':'FAIL','error':str(exc),'limitation':'Audit failure is not a scientific negative result.'},indent=2)+'\n')
  raise
