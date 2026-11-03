"""Apply frozen development gates after score seal."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from common import ROOT,OUT,sha256,save_json
P=ROOT/'research/outputs/anchor_chroma_residual_v1/protocol.json';ARMS=('identity_1nn','centered_chroma','global_chroma','uncentered_chroma','shifted_chroma','centered_luminance','chroma_only');ALL=ARMS+('full8_1nn','tta_four')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);a=ap.parse_args();run=a.run;p=json.loads(P.read_text());done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());rows=json.loads((run/'scores.json').read_text());par=json.loads((run/'parity.json').read_text())['distance_checks'];cfg=json.loads((run/'run_config.json').read_text())
 if sha256(__file__)!=p['analyzer_sha256'] or sha256(P)!=seal['protocol_sha256'] or cfg['protocol_sha256']!=sha256(P) or sha256(run/'scores.json')!=seal['scores_sha256'] or sha256(run/'centering.json')!=seal['centering_sha256'] or done['forwards']!=271 or done['scores']!=6048 or len(par)!=12 or max(x['max_abs'] for x in par)>2e-5:raise ValueError('RUN_SEAL_PARITY')
 prev=json.loads((ROOT/p['identity_prior_path']).read_text());key=lambda r:(r['image'],r['class_name'],r['role'],r['seed'],r['k']);old={key(r):r['score'] for r in prev if r['arm']=='A1_no_rotation' and r['k']==4};new={key(r):r['score'] for r in rows if r['arm']=='identity_1nn'}
 if len(old)!=672 or old.keys()!=new.keys():raise ValueError('IDENTITY_REPLAY_COUNT')
 replay=max(abs(old[k]-new[k]) for k in old)
 if replay>2e-5:raise ValueError('IDENTITY_REPLAY')
 selection=json.loads((OUT/'selection_manifest.json').read_text());labels={r['image']:r['label']=='anomaly' for r in selection['samples']};groups=collections.defaultdict(list)
 for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[]
 for (cl,seed,arm),rs in sorted(groups.items()):
  cal=[r['score'] for r in rs if r['role']=='calibration'];dev=[r for r in rs if r['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP')
  t=max(cal);y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);metrics.append({'class':cl,'seed':seed,'arm':arm,'threshold':t,'fp':int(((~y)&(v>t)).sum()),'fn':int((y&(v<=t)).sum()),'auroc':float(roc_auc_score(y,v))})
 patches=[]
 for r in selection['samples']:
  if r['role']!='development_query' or r['label']!='anomaly':continue
  token=hashlib.sha256(r['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0
  for seed in cfg['config']['reference_seeds']:
   m=np.load(run/r['class_name']/f'seed{seed}'/'k4'/f'{token}.npz')
   if not gt.any() or gt.all() or len(gt)!=len(m['identity_1nn']):raise ValueError('GT_GRID')
   patches.append({'class':r['class_name'],'image':r['image'],'seed':seed,**{arm:float(average_precision_score(gt,m[arm])) for arm in ARMS}})
 if len(metrics)!=108 or len(patches)!=144:raise ValueError('METRIC_COUNT')
 M={a:{'fp_per_48':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn_per_48':sum(x['fn'] for x in metrics if x['arm']==a)/3,'macro_auroc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a]))} for a in ALL};A={a:float(np.mean([x[a] for x in patches])) for a in ARMS};c=M['centered_chroma'];base=M['identity_1nn'];sh=M['shifted_chroma'];glob=M['global_chroma'];raw=M['uncentered_chroma'];lum=M['centered_luminance'];full=M['full8_1nn'];tta=M['tta_four'];improve=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='centered_chroma')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='identity_1nn') for cl in cfg['config']['classes'])
 gates={'fn_vs_identity':c['fn_per_48']<=base['fn_per_48']-1,'fp_vs_identity':c['fp_per_48']<=base['fp_per_48']+1,'fn_vs_shifted':c['fn_per_48']<=sh['fn_per_48']-1,'fp_vs_shifted':c['fp_per_48']<=sh['fp_per_48']+.5,'fn_vs_global':c['fn_per_48']<=glob['fn_per_48']-1,'fp_vs_global':c['fp_per_48']<=glob['fp_per_48']+1,'fn_vs_uncentered':c['fn_per_48']<=raw['fn_per_48']+1,'fp_vs_uncentered':c['fp_per_48']<=raw['fp_per_48']+1,'fn_vs_luminance':c['fn_per_48']<=lum['fn_per_48']+1,'fp_vs_luminance':c['fp_per_48']<=lum['fp_per_48']+1,'fn_vs_full8':c['fn_per_48']<=full['fn_per_48']+1,'fp_vs_full8':c['fp_per_48']<=full['fp_per_48']+1,'fn_vs_tta':c['fn_per_48']<=tta['fn_per_48']+1,'fp_vs_tta':c['fp_per_48']<=tta['fp_per_48']+1,'auroc_vs_identity':c['macro_auroc']>=base['macro_auroc'],'grid_ap_vs_identity':A['centered_chroma']>=A['identity_1nn'],'grid_ap_vs_shifted':A['centered_chroma']>=A['shifted_chroma'],'grid_ap_vs_global':A['centered_chroma']>=A['global_chroma'],'two_classes_fn_improve':improve>=2}
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/patch_metrics.json',patches);save_json(run/'analysis/summary.json',{'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET','gates':gates,'mean_metrics':M,'grid_ap':A,'identity_replay_rows':len(old),'identity_replay_max_abs_error':replay,'classes_with_fn_improvement':improve,'scope':'Exposed development data, seeds share images; Per-source centering is transductive and can absorb broad defects; no physical color constancy established. GT-grid AP is not pixel AP/AUPRO. Single deterministic shifted-chroma control is not a randomization test. No independent confirmation.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
