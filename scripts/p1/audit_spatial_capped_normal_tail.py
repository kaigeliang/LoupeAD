"""Independent sorted-quantile, saved-map, metric and gate replay."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from common import ROOT,sha256,save_json
from audit_depth_screen import auc_binary,ap_binary
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();plan=json.loads((ROOT/'research/outputs/spatial_capped_normal_tail_v1/protocol.json').read_text());old=Path(plan['old_root']);sel=json.loads((ROOT/plan['selection_path']).read_text());labels={x['image']:bool(x['label']) for x in sel['samples']};src=json.loads((old/'scores.json').read_text());source={(r['class_name'],r['seed'],r['image'],r['arm']):r['score'] for r in src};manifest=json.loads((old/'map_manifest.json').read_text());maps={(x['class'],x['seed'],x['image']):x for x in manifest};fits=json.loads((run/'fit_manifest.json').read_text());rows=json.loads((run/'scores.json').read_text());metrics=json.loads((run/'metrics.json').read_text());summary=json.loads((run/'summary.json').read_text());components=json.loads((old/'analysis/components.json').read_text());score={(r['class'],r['seed'],r['image'],r['arm']):r['score'] for r in rows};errors=[];decisions={};visited=0
if len(fits)!=45 or len(score)!=32022 or len(metrics)!=270:raise ValueError('COUNT_OR_DUPLICATE')
def quantile(v):
 x=sorted(float(q) for q in v);pos=(len(x)-1)*.9;i=int(pos);f=pos-i;return x[i]*(1-f)+x[min(i+1,len(x)-1)]*f
def get(c,s,im):
 global visited
 entry=maps[(c,s,im)];path=old/entry['path']
 if sha256(path)!=entry['sha256']:raise ValueError('MAP_SHA_MISMATCH')
 z=np.load(path);visited+=1;return z['single'].reshape(32,32).astype(np.float64),z['keep'].reshape(32,32).astype(bool)
def top(v):
 z=sorted(v.ravel());return sum(z[-10:])/10
for f in fits:
 c=f['class'];s=f['seed'];spec=sel['classes'][c];ordered=sorted(spec['calibration'],key=lambda i:hashlib.sha256(('spatial-tail-v1|'+c+'|'+i).encode()).hexdigest())
 if f['fit_images']!=ordered[:10] or f['calibration_images']!=ordered[10:]:raise ValueError('SPLIT_MISMATCH')
 path=run/f['fit_path'];
 if sha256(path)!=f['fit_sha256']:raise ValueError('FIT_SHA_MISMATCH')
 z=np.load(path);data=[get(c,s,im) for im in f['fit_images']];pool=[float(v) for d,k in data for v in d[k]];globalq=quantile(pool);prior=np.zeros((32,32));counts=np.zeros((32,32),dtype=int)
 for i in range(32):
  for j in range(32):
   values=[d[i,j] for d,k in data if k[i,j]];counts[i,j]=len(values);prior[i,j]=quantile(values) if len(values)>=5 else globalq
 h=hashlib.sha256(f'spatial-tail-permutation-v1|{c}|{s}'.encode()).digest();perm=np.random.default_rng(int.from_bytes(h[:8],'big')).permutation(1024)
 if not np.array_equal(counts,z['count']) or not np.array_equal(perm,z['permutation']):raise ValueError('FIT_COUNT_OR_PERM_MISMATCH')
 errors.extend([abs(globalq-f['global_q']),float(np.max(np.abs(prior-z['q90'])))]);shuffled=prior.ravel()[perm].reshape(32,32)
 for im in f['calibration_images']+spec['queries']:
  d,k=get(c,s,im);base=top(np.where(k,d,0));vals={'baseline':base,'rotation':source[(c,s,im,'score_mean')],'spatial_capped':top(np.where(k,np.maximum(.5*d,d-prior),0)),'spatial_uncapped':top(np.where(k,np.maximum(d-prior,0),0)),'shuffled_capped':top(np.where(k,np.maximum(.5*d,d-shuffled),0)),'global_capped':top(np.where(k,np.maximum(.5*d,d-globalq),0))}
  for arm,v in vals.items():errors.append(abs(v-score[(c,s,im,arm)]))
  errors.append(abs(base-source[(c,s,im,'single')]))
if visited!=5787:raise ValueError('MAP_COUNT_MISMATCH')
for m in metrics:
 g=[r for r in rows if r['class']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query'];y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);t=max(cal);pred=v>t;errors.extend([abs(t-m['threshold']),abs(auc_binary(y,v)-m['auroc']),abs(ap_binary(y,v)-m['ap']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])]);decisions[(m['class'],m['seed'],m['arm'])]={r['image']:bool(x) for r,x in zip(dev,pred)}
per={}
for c in sel['classes']:
 g=[m for m in metrics if m['class']==c];avg=lambda a,k:sum(m[k] for m in g if m['arm']==a)/3;N=g[0]['normal_count'];A=g[0]['anomaly_count'];cc=[x for x in components if x['class']==c];den=sum(x['small_components'] for x in cc);per[c]={}
 for arm in ('baseline','spatial_capped','spatial_uncapped','shuffled_capped'):
  per[c][arm]={'fpr':avg(arm,'fp')/N,'recall':1-avg(arm,'fn')/A,'auroc':avg(arm,'auroc'),'joint':sum(x['small_components_pixel_hit']*int(decisions[(c,x['seed'],arm)][x['image']]) for x in cc)/den if den else None}
 mean=lambda vals:sum(vals)/len(vals)
macro=lambda arm,k:mean([v[arm][k] for v in per.values()]);small=[v for v in per.values() if v['baseline']['joint'] is not None];joint=lambda a,b:mean([v[a]['joint']-v[b]['joint'] for v in small]);d={'fpr':macro('spatial_capped','fpr')-macro('baseline','fpr'),'recall':macro('spatial_capped','recall')-macro('baseline','recall'),'auroc':macro('spatial_capped','auroc')-macro('baseline','auroc'),'small_joint':joint('spatial_capped','baseline'),'vs_shuffled_fpr':macro('spatial_capped','fpr')-macro('shuffled_capped','fpr'),'vs_shuffled_recall':macro('spatial_capped','recall')-macro('shuffled_capped','recall'),'cap_vs_uncapped_small_joint':joint('spatial_capped','spatial_uncapped')}
for k,v in d.items():errors.append(abs(v-summary['macro_deltas'][k]))
seed_d=[]
for s in (17,29,43):
 vals=[]
 for c in sel['classes']:
  g={m['arm']:m for m in metrics if m['class']==c and m['seed']==s};vals.append((g['spatial_capped']['fp']-g['baseline']['fp'])/g['baseline']['normal_count'])
 seed_d.append(mean(vals))
for i,x in enumerate(seed_d):errors.append(abs(x-summary['seed_fpr_deltas'][i]))
good=(len(small)>=10 and d['fpr']<=-.005 and d['recall']>=-.01 and d['auroc']>=-.005 and d['small_joint']>=-.02 and min(v['spatial_capped']['recall']-v['baseline']['recall'] for v in per.values())>=-.10 and d['vs_shuffled_fpr']<=-.002 and d['vs_shuffled_recall']>=-.01 and sum(v<0 for v in seed_d)>=2);expected='INCONCLUSIVE_SMALL_COMPONENT_COVERAGE' if len(small)<10 else ('SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET')
if max(errors)>1e-8 or summary['status']!=expected:raise ValueError('NUMERIC_OR_GATE_MISMATCH')
out={'status':'PASS','map_files':visited,'fit_groups':len(fits),'score_rows':len(score),'metric_groups':len(metrics),'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),'scope':'Recomputed saved score-map quantiles, permutations, scalar metrics, original-map joint hits and gate; no independent encoder, GT masks, pixel maps or calibration sampling independence.'};save_json(run/'independent_audit.json',out);print(json.dumps(out,indent=2))
