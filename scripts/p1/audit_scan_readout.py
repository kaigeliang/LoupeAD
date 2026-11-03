"""Independent integral-image scan, score, split and gate audit."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import ap_binary,auc_binary

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
plan=json.loads((ROOT/'research/outputs/scan_readout_screen_v1/protocol.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());fit=json.loads((run/'analysis/fit_stats.json').read_text());scores=json.loads((run/'analysis/scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());seal=json.loads((run/'analysis/readout_seal.json').read_text())
if len(maps)!=1056 or len(fit)!=24 or len(scores)!=4896 or len(metrics)!=60 or sha256(run/'analysis/scores.json')!=seal['scores_sha256']:raise ValueError('INPUT_COUNT_OR_SEAL_MISMATCH')
fitted={(r['class'],r['seed'],r['arm']):r for r in fit};by_scores={(r['class'],r['seed'],r['image'],r['role'],r['arm']):r['score'] for r in scores}
if len(by_scores)!=4896:raise ValueError('DUPLICATE_SCORE')
errors=[];counts=collections.Counter();scan_components=collections.defaultdict(list)
for rec in maps:
 path=run/rec['path']
 if sha256(path)!=rec['sha256']:raise ValueError('MAP_HASH_MISMATCH')
 m=np.load(path);h,w=map(int,m['grid_hw']);d=m['raw_distance'].reshape(h,w);keep=m['keep_mask'].reshape(h,w).astype(bool)
 if not keep.any():raise ValueError('EMPTY_MASK')
 salt='scan-permute-v1|'+rec['class']+'|'+str(rec['seed'])+'|'+rec['image'];seed=int(hashlib.sha256(salt.encode()).hexdigest()[:16],16)
 shuffled=d.copy();shuffled[keep]=d[keep][np.random.default_rng(seed).permutation(int(keep.sum()))]
 for arm,values in (('scan',d),('permuted_scan',shuffled)):
  mask=keep.astype(np.int64);weighted=values.astype(np.float64)*mask
  def integral(x):return np.pad(np.cumsum(np.cumsum(x,axis=0),axis=1),((1,0),(1,0)))
  a=integral(weighted);b=integral(mask);maxima=[]
  for n in (2,4,8):
   v=a[n:,n:]-a[:-n,n:]-a[n:,:-n]+a[:-n,:-n];cnt=b[n:,n:]-b[:-n,n:]-b[n:,:-n]+b[:-n,:-n];good=cnt>=n*n//2
   if not good.any():raise ValueError('NO_VALID_WINDOW')
   maxima.append(float((v[good]/cnt[good]).max()))
  f=fitted[(rec['class'],rec['seed'],arm)];z=(np.asarray(maxima)-f['mean'])/f['std_ddof1'];actual=by_scores[(rec['class'],rec['seed'],rec['image'],rec['role'],arm)]
  errors.append(abs(float(max(z))-actual));counts['map_arm_checks']+=1
  if rec['role']=='normal_fit':scan_components[(rec['class'],rec['seed'],arm)].append(maxima)
 captured=by_scores[(rec['class'],rec['seed'],rec['image'],rec['role'],'max')]
 if abs(float(d[keep].max())-captured)>1e-12:raise ValueError('MAX_SCORE_MISMATCH')
for key,vals in scan_components.items():
 f=fitted[key];a=np.asarray(vals);errors.extend(np.abs(a.mean(axis=0)-f['mean']).tolist());errors.extend(np.abs(a.std(axis=0,ddof=1)-f['std_ddof1']).tolist())
if len(scan_components)!=24 or any(len(x)!=32 for x in scan_components.values()):raise ValueError('FIT_COUNT_MISMATCH')
if max(errors)>1e-3:raise ValueError('INTEGRAL_SCAN_PARITY_FAIL:'+str(max(errors)))
selection=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:x['label']=='anomaly' for x in selection['samples'] if x['role']=='development_query'};metric_errors=[]
for m in metrics:
 g=[x for x in scores if x['class']==m['class'] and x['seed']==m['seed'] and x['arm']==m['arm']];cal=sorted(x['score'] for x in g if x['role']=='calibration');dev=[x for x in g if x['role']=='development_query']
 if len(cal)!=32 or len(dev)!=24:raise ValueError('METRIC_GROUP_SIZE')
 y=np.array([labels[x['image']] for x in dev]);s=np.array([x['score'] for x in dev]);pred=s>cal[-1]
 metric_errors.extend([abs(auc_binary(y,s)-m['auroc']),abs(ap_binary(y,s)-m['ap']),abs(cal[-1]-m['threshold']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
if max(metric_errors)>1e-12:raise ValueError('METRIC_PARITY_FAIL')
classes=plan['input_sha256'] # Independently recompute score totals and per-class checks.
for arm in ('top1','max','scan','permuted_scan','rotation_score_mean'):
 for field in ('fp','fn'):
  val=sum(x[field] for x in metrics if x['arm']==arm)/3
  if abs(val-summary['mean_'+field+'_per_48'][arm])>1e-12:raise ValueError('TOTAL_MISMATCH')
 if abs(np.mean([x['auroc'] for x in metrics if x['arm']==arm])-summary['macro_auroc'][arm])>1e-12:raise ValueError('AUROC_TOTAL_MISMATCH')
for cls,vals in summary['per_class_scan_minus_top1'].items():
 for field in ('fp','fn','auroc'):
  a=sum(x[field] for x in metrics if x['class']==cls and x['arm']=='scan')/3;b=sum(x[field] for x in metrics if x['class']==cls and x['arm']=='top1')/3
  if abs(a-b-vals[field])>1e-12:raise ValueError('CLASS_DELTA_MISMATCH')
f=summary['mean_fp_per_48'];n=summary['mean_fn_per_48'];u=summary['macro_auroc'];d=summary['per_class_scan_minus_top1']
good=(n['scan']<=n['top1']-2 and f['scan']<=f['top1']+1 and n['scan']<=n['max']+1 and f['scan']<=f['max']+1 and u['scan']>=u['top1']-.02 and u['scan']>=u['permuted_scan']+.01 and max(v['fn'] for v in d.values())<=2 and sum(v['fn']<0 for v in d.values())>=2)
if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET'):raise ValueError('GATE_MISMATCH')
result={'status':'PASS','map_arm_checks':counts['map_arm_checks'],'fit_groups':len(scan_components),'metric_groups':len(metrics),
        'max_independent_scan_abs_error':max(errors),'max_metric_abs_error':max(metric_errors),'audit_sha256':sha256(__file__),
        'scope':'Independent integral-image reconstruction of fixed scan components and saved score arithmetic; uses saved maps/masks, not independent re-encoding, source group or confirmation validation.'}
save_json(run/'analysis/independent_audit.json',result);print(json.dumps(result,indent=2))
