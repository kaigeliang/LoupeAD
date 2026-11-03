"""Independent saved-score, pooled-map and sampled joint-component audit."""
import argparse,collections,hashlib,json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter,label
from common import ROOT,save_json,sha256
from audit_depth_screen import auc_binary,ap_binary

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
sel=json.loads((ROOT/'research/outputs/mvtec_rotation_expanded_v1/selection.json').read_text());plan=json.loads((ROOT/'research/outputs/mvtec_rotation_expanded_v1/protocol.json').read_text());rows=json.loads((run/'scores.json').read_text());manifest=json.loads((run/'map_manifest.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());components=json.loads((run/'analysis/components.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());labels={x['image']:bool(x['label']) for x in sel['samples']};items={x['image']:x for x in sel['samples']}
if len(rows)!=40509 or len(manifest)!=5787 or len(metrics)!=315 or len(components)!=3630:raise ValueError('COUNT_MISMATCH')
score={(x['class_name'],x['seed'],x['image'],x['arm']):x['score'] for x in rows};maps={(x['class'],x['seed'],x['image']):x for x in manifest};
if len(score)!=len(rows) or len(maps)!=len(manifest):raise ValueError('DUPLICATE_KEY')
errors=[]
for x in manifest:
 path=run/x['path']
 if sha256(path)!=x['sha256']:raise ValueError('MAP_SHA_MISMATCH')
 m=np.load(path);h,w=map(int,m['grid_hw']);keep=m['keep'].ravel().astype(bool);n=max(1,int(h*w*.01))
 for arm in ('single','aligned_mean'):
  arr=m[arm].ravel().astype(np.float64);v=float(np.sort(arr)[-n:].mean());errors.append(abs(v-score[(x['class'],x['seed'],x['image'],arm)]))
 k=(x['class'],x['seed'],x['image']);v=[score[k+(a,)] for a in ('single','view90','view180','view270')]
 errors.extend([abs((v[0]+v[2])/2-score[k+('two_mean',)]),abs(sum(v)/4-score[k+('score_mean',)])])
 if score[k+('aligned_mean',)]>score[k+('score_mean',)]+1e-6:raise ValueError('TOPK_CONVEXITY_FAIL')
for m in metrics:
 g=[r for r in rows if r['class_name']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];cal=sorted(r['score'] for r in g if r['role']=='calibration');dev=[r for r in g if r['role']=='development_query']
 if len(cal)!=20 or len(dev)!=len(sel['classes'][m['class']]['queries']):raise ValueError('GROUP_MISMATCH')
 y=np.array([labels[x['image']] for x in dev]);v=np.array([x['score'] for x in dev]);pred=v>cal[-1]
 errors.extend([abs(auc_binary(y,v)-m['auroc']),abs(ap_binary(y,v)-m['ap']),abs(cal[-1]-m['threshold']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
# Independent direct component counting for a predeclared hash-first anomalous image per class, all three seeds.
checked=0;data=Path(plan['data_root']);crec={(x['class'],x['seed'],x['image']):x for x in components}
for cls in sel['classes']:
 candidates=[x for x in sel['samples'] if x['class']==cls and x['role']=='development_query' and x['label']==1]
 candidates.sort(key=lambda x:hashlib.sha256(('expanded-component-audit-v1|'+x['image']).encode()).hexdigest())
 x=candidates[0];raw=cv2.imread(str(data/x['mask']),cv2.IMREAD_GRAYSCALE);mask=raw>0
 if sha256(data/x['mask'])!=x['mask_sha256']:raise ValueError('MASK_SHA_MISMATCH')
 lab,n=label(mask,np.ones((3,3),dtype=np.uint8));area=np.bincount(lab.ravel())[1:];small=[i+1 for i,a in enumerate(area) if a*448**2/(mask.shape[0]*mask.shape[1])<=196]
 for seed in (17,29,43):
  cal=[]
  for image in sel['classes'][cls]['calibration']:
   z=np.load(run/maps[(cls,seed,image)]['path']);h,w=map(int,z['grid_hw']);im=cv2.resize(z['single'].reshape(h,w).astype(np.float32),(w*14,h*14),interpolation=cv2.INTER_LINEAR);cal.append(float(gaussian_filter(im.astype(np.float64),sigma=4).max()))
  z=np.load(run/maps[(cls,seed,x['image'])]['path']);h,w=map(int,z['grid_hw']);rh,rw=map(int,z['resized_hw']);im=cv2.resize(z['single'].reshape(h,w).astype(np.float32),(w*14,h*14),interpolation=cv2.INTER_LINEAR);im=gaussian_filter(im.astype(np.float64),sigma=4)
  canvas=np.zeros((rh,rw));canvas[:h*14,:w*14]=im;native=cv2.resize(canvas,(mask.shape[1],mask.shape[0]),interpolation=cv2.INTER_LINEAR);hit=native>max(cal)
  num=sum(int(np.count_nonzero(hit[lab==i]))>=.1*int(area[i-1]) for i in small);rec=crec[(cls,seed,x['image'])]
  if rec['small_components']!=len(small) or rec['small_components_pixel_hit']!=num or abs(rec['pixel_threshold']-max(cal))>1e-12:raise ValueError('COMPONENT_CHECK_MISMATCH')
  checked+=1
if max(errors)>1e-6:raise ValueError('NUMERIC_MISMATCH:'+str(max(errors)))
v=list(summary['per_class'].values());md=lambda k:sum(x[k] for x in v)/len(v);small=[x for x in v if x['small_components_repeated_seeds']>0]
if abs(md('recall_delta')-summary['macro_recall_delta'])>1e-12 or abs(md('fpr_delta')-summary['macro_fpr_delta'])>1e-12 or abs(md('auroc_delta')-summary['macro_auroc_delta'])>1e-12:raise ValueError('SUMMARY_MISMATCH')
sm=sum(x['small_joint_recall_score_mean']-x['small_joint_recall_single'] for x in small)/len(small) if small else None
if sm is not None and abs(sm-summary['macro_small_joint_recall_delta'])>1e-12:raise ValueError('SMALL_SUMMARY_MISMATCH')
for j,seed in enumerate((17,29,43)):
 diffs=[]
 for cls in sel['classes']:
  g={x['arm']:x for x in metrics if x['class']==cls and x['seed']==seed}
  diffs.append((g['single']['fn']-g['score_mean']['fn'])/g['single']['anomaly_count'])
 if abs(sum(diffs)/len(diffs)-summary['seed_macro_recall_deltas'][j])>1e-12:raise ValueError('SEED_RECALL_MISMATCH')
good=(md('recall_delta')>=.01 and md('fpr_delta')<=.01 and md('auroc_delta')>=-.005 and sm is not None and len(small)>=10 and sm>=-.02 and min(x['recall_delta'] for x in v)>=-.10 and sum(x>0 for x in summary['seed_macro_recall_deltas'])>=2)
expected='INCONCLUSIVE_SMALL_COMPONENT_COVERAGE' if len(small)<10 else ('DEVELOPMENT_GATE_MET' if good else 'DEVELOPMENT_GATE_NOT_MET')
if summary['status']!=expected:raise ValueError('GATE_MISMATCH')
out={'status':'PASS','map_score_groups':len(manifest),'metric_groups':len(metrics),'component_image_seed_checks':checked,'max_abs_error':max(errors),
     'auditor_sha256':sha256(__file__),'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),
     'scope':'Saved map/score arithmetic plus 45 hash-selected component checks using same interpolation and smoothing libraries. No independent full component evaluation, re-encoding, blinded review or confirmation.'}
save_json(run/'analysis/independent_audit.json',out);print(json.dumps(out,indent=2))
