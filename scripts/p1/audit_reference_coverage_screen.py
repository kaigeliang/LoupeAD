"""Independently replay support selections, reverse scores and evaluation."""
import hashlib,heapq,json,statistics
from pathlib import Path
import numpy as np
from common import ROOT,OUT,sha256,save_json
from audit_depth_screen import auc_binary,ap_binary
import argparse
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();rows=json.loads((run/'scores.json').read_text());meta=json.loads((run/'reference_selection.json').read_text());manifest=json.loads((run/'map_manifest.json').read_text());metrics=json.loads((run/'metrics.json').read_text());summary=json.loads((run/'summary.json').read_text());labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};keys={(r['class'],r['seed'],r['image'],r['arm']):r['score'] for r in rows};groups={}
if len(keys)!=3360 or len(meta)!=48 or len(manifest)!=672 or len(metrics)!=60:raise ValueError('COUNT_OR_DUPLICATE')
for x in meta:groups.setdefault((x['class'],x['seed']),[]).append(x)
for (cls,seed),g in groups.items():
 if len(g)!=4:raise ValueError('REF_COUNT')
 for j,x in enumerate(g):
  support=x['support_values'];n=len(support)//2;expected=sorted(range(len(support)),key=lambda i:(support[i],i))[:n];h=hashlib.sha256(f'coverage-v1|{cls}|{seed}|{j}'.encode()).digest();rnd=np.random.default_rng(int.from_bytes(h[:8],'big')).permutation(len(support))[:n].tolist()
  if x['supported_indexes']!=expected or x['random_indexes']!=rnd or x['selected']!=n:raise ValueError('SELECTION_MISMATCH')
def top(values):
 n=max(1,int(len(values)*.01));return sum(heapq.nlargest(n,values))/n
errors=[]
for m in manifest:
 path=run/m['path']
 if sha256(path)!=m['sha256']:raise ValueError('MAP_SHA_MISMATCH')
 z=np.load(path);g=groups[(m['class'],m['seed'])];d=[z[f'd{j}'].tolist() for j in range(4)];r=statistics.median(top(v) for v in d);s=statistics.median(top([v[i] for i in x['supported_indexes']]) for v,x in zip(d,g));u=statistics.median(top([v[i] for i in x['random_indexes']]) for v,x in zip(d,g))
 for arm,v in [('reverse_full',r),('reverse_supported',s),('reverse_random',u)]:errors.append(abs(v-keys[(m['class'],m['seed'],m['image'],arm)]))
for m in metrics:
 g=[r for r in rows if r['class']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query'];y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);t=max(cal);pred=v>t;errors.extend([abs(t-m['threshold']),abs(auc_binary(y,v)-m['auroc']),abs(ap_binary(y,v)-m['ap']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
arms=('baseline','rotation','reverse_full','reverse_random','reverse_supported');fp={a:sum(m['fp'] for m in metrics if m['arm']==a)/3 for a in arms};fn={a:sum(m['fn'] for m in metrics if m['arm']==a)/3 for a in arms};auc={a:sum(m['auroc'] for m in metrics if m['arm']==a)/12 for a in arms}
for a in arms:errors.extend([abs(fp[a]-summary['mean_fp_per_48'][a]),abs(fn[a]-summary['mean_fn_per_48'][a]),abs(auc[a]-summary['macro_auroc'][a])])
d={}
for cls in ('pcb1','macaroni1','capsules','cashew'):
 g=[m for m in metrics if m['class']==cls];d[cls]=sum(m['fn'] for m in g if m['arm']=='reverse_supported')/3-sum(m['fn'] for m in g if m['arm']=='baseline')/3
ok=fn['reverse_supported']<=fn['baseline']-1 and fp['reverse_supported']<=fp['baseline']+2 and auc['reverse_supported']>=auc['baseline']-.02 and max(d.values())<=3 and fn['reverse_supported']<=fn['reverse_random']-.5 and fp['reverse_supported']<=fp['reverse_random']+1
if max(errors)>1e-6 or summary['status']!=('SCREEN_CONTINUE_ONLY' if ok else 'SCREEN_CRITERIA_NOT_MET'):raise ValueError('GATE_OR_SCORE_MISMATCH')
out={'status':'PASS','reference_groups':len(meta),'distance_files':len(manifest),'reverse_scores':len(manifest)*3,'metric_groups':len(metrics),'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),'scope':'Replay of saved support values, reference indices, reverse distances and image metrics; does not independently re-encode, recompute full cross-reference distances or establish absence semantics.'};save_json(run/'independent_audit.json',out);print(json.dumps(out,indent=2))
