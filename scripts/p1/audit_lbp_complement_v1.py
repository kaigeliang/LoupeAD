"""Independent saved-descriptor, fusion and metric audit after score seal."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,save_json,sha256
out=Path(sys.argv[1]);p=json.loads((ROOT/'research/outputs/lbp_complement_screen_v1/protocol.json').read_text());sel=json.loads((OUT/'selection_manifest.json').read_text());scores=json.loads((out/'scores.json').read_text());metrics=json.loads((out/'analysis/metrics.json').read_text());summary=json.loads((out/'analysis/summary.json').read_text());fit=json.loads((out/'fit_receipt.json').read_text());F=np.load(out/'descriptors.npz');D=np.load(out/'patch_distances.npz');old=json.loads((ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json').read_text());base={(x['class_name'],x['seed'],x['image']):x['score'] for x in old if x['arm']=='score_mean'}
tok=lambda s:hashlib.sha256(s.encode()).hexdigest()[:16]
order=lambda v:sorted(v,key=lambda x:hashlib.sha256(('lbp-complement-v1|'+x).encode()).hexdigest())
R={(x['class'],x['seed'],x['role'],x['image'],x['arm']):x['score'] for x in scores};g=collections.defaultdict(list)
for x in scores:g[x['class'],x['seed'],x['arm']].append(x)
maxmap=0.;maxscore=0.;ncheck=0
for rec in fit:
 cl,seed=rec['class'],rec['seed'];s=sel['classes'][cl];cal=order(s['calibration']);assert rec['fit']==cal[:16] and rec['threshold']==cal[16:];q=s['queries']['normal']+s['queries']['anomaly'];bank=np.concatenate([F[tok(x)] for x in s['references'][str(seed)]['4']]);
 for path in (q[0],q[-1]):
  query=F[tok(path)].astype(np.float64);nearest=[]
  for v in query:nearest.append(np.abs(bank.astype(np.float64)-v).sum(axis=1).min())
  key=f'{cl}_{seed}_{tok(path)}';maxmap=max(maxmap,float(np.max(np.abs(np.asarray(nearest)-D[key]))));ncheck+=1
 def raw(path):return float(D[f'{cl}_{seed}_{tok(path)}'].max())
 for role,paths in [('development_query',q),('fit',rec['fit']),('calibration',rec['threshold'])]:
  sort=order(paths);paired={x:sort[(i+1)%len(sort)] for i,x in enumerate(sort)}
  for path in paths:
   a=(base[cl,seed,path]-rec['rotation_median'])/rec['rotation_scale'];b=(raw(path)-rec['texture_median'])/rec['texture_scale'];z=(raw(paired[path])-rec['texture_median'])/rec['texture_scale'];expected={'rotation':a,'texture':b,'max_fusion':max(a,b),'mean_fusion':(a+b)/2,'mismatch_max':max(a,z)}
   for arm,v in expected.items():maxscore=max(maxscore,abs(R[cl,seed,role,path,arm]-v))
labels={x['image']:int(x['label']=='anomaly') for x in sel['samples']};err=0.
for m in metrics:
 if m['arm']=='rotation32':
  xs=[x for x in old if x['class_name']==m['class'] and x['seed']==m['seed'] and x['arm']=='score_mean'];cal=[x['score'] for x in xs if x['role']=='calibration'];dev=[x for x in xs if x['role']=='development_query']
 else:
  xs=g[m['class'],m['seed'],m['arm']];cal=[x['score'] for x in xs if x['role']=='calibration'];dev=[x for x in xs if x['role']=='development_query']
 t=max(cal);y=np.array([labels[x['image']] for x in dev]);v=np.array([x['score'] for x in dev]);assert m['fp']==sum((y==0)&(v>t)) and m['fn']==sum((y==1)&(v<=t));err=max(err,abs(t-m['threshold']),abs(roc_auc_score(y,v)-m['auroc']),abs(average_precision_score(y,v)-m['ap']))
M={a:{'fp':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==a)/3,'auroc':np.mean([x['auroc'] for x in metrics if x['arm']==a]),'ap':np.mean([x['ap'] for x in metrics if x['arm']==a])} for a in ('rotation','max_fusion','mean_fusion','mismatch_max','rotation32')};c=M['max_fusion'];r=M['rotation'];sh=M['mismatch_max'];full=M['rotation32'];avg=M['mean_fusion'];n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='max_fusion')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='rotation') for cl in p['classes']);gates={'fn_vs_rotation':c['fn']<=r['fn']-1,'fp_vs_rotation':c['fp']<=r['fp']+1,'fn_vs_mismatch':c['fn']<=sh['fn']-1,'fp_vs_mismatch':c['fp']<=sh['fp']+.5,'fn_vs_rotation32':c['fn']<=full['fn']+1,'fp_vs_rotation32':c['fp']<=full['fp']+1,'fn_vs_mean':c['fn']<=avg['fn']+1,'fp_vs_mean':c['fp']<=avg['fp']+1,'auroc_vs_rotation':c['auroc']>=r['auroc'],'ap_vs_rotation':c['ap']>=r['ap'],'two_classes_fn_improve':n>=2}
assert gates==summary['gates'] and len(metrics)==72 and len(scores)==3360 and ncheck==24 and maxmap<1e-6 and maxscore<2e-5 and err<1e-12
save_json(out/'analysis/independent_audit.json',{'status':'PASS','metric_groups':len(metrics),'fusion_scores':len(scores),'brute_force_distance_maps_sampled':ncheck,'max_sample_map_error':maxmap,'max_score_error_from_float32_saved_maps':maxscore,'max_metric_error':err,'gate_checks':len(gates),'summary_sha256':sha256(out/'analysis/summary.json'),'limitations':'Recomputed 24 maps from saved descriptors and all fusion rows and metrics. Did not independently decode input images, compute LBP codes, or reconstruct all 672 query-to-bank distance matrices; normal fit receipts are not independently refit here.'});print('AUDIT_PASS',ncheck,maxmap,maxscore,err)
