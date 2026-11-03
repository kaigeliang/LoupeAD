"""Evaluate fixed matched-patch response after score sealing."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
P=ROOT/'research/outputs/matched_patch_intervention_v1/protocol.json';ARMS=('identity_1nn','matched_response','wrong_response','response_only','top_score','full8_1nn','tta_four')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);run=ap.parse_args().run;p=json.loads(P.read_text());done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());rows=json.loads((run/'scores.json').read_text());par=json.loads((run/'parity.json').read_text())['distance_checks'];cfg=json.loads((run/'run_config.json').read_text());records=json.loads((run/'interventions.json').read_text())
 if sha256(__file__)!=p['analyzer_sha256'] or sha256(P)!=seal['protocol_sha256'] or cfg['protocol_sha256']!=sha256(P) or sha256(run/'scores.json')!=seal['scores_sha256'] or sha256(run/'interventions.json')!=seal['interventions_sha256'] or done['forwards']!=1615 or done['scores']!=4704 or len(records)!=672 or len(par)!=12 or max(x['max_abs'] for x in par)>2e-5:raise ValueError('SEAL_COUNT_PARITY')
 prior=json.loads((ROOT/p['identity_prior_path']).read_text());key=lambda r:(r['image'],r['class_name'],r['role'],r['seed'],r['k']);old={key(r):r['score'] for r in prior if r['arm']=='A1_no_rotation' and r['k']==4};new={key(r):r['score'] for r in rows if r['arm']=='identity_1nn'}
 if len(old)!=672 or old.keys()!=new.keys():raise ValueError('IDENTITY_REPLAY_COUNT')
 replay=max(abs(old[k]-new[k]) for k in old)
 if replay>2e-5:raise ValueError('IDENTITY_REPLAY')
 labels={r['image']:r['label']=='anomaly' for r in json.loads((OUT/'selection_manifest.json').read_text())['samples']};groups=collections.defaultdict(list)
 for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[]
 for (cl,seed,arm),rs in sorted(groups.items()):
  cal=[r['score'] for r in rs if r['role']=='calibration'];dev=[r for r in rs if r['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP')
  t=max(cal);y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);metrics.append({'class':cl,'seed':seed,'arm':arm,'threshold':t,'fp':int(((~y)&(v>t)).sum()),'fn':int((y&(v<=t)).sum()),'auroc':float(roc_auc_score(y,v)),'ap':float(average_precision_score(y,v))})
 if len(metrics)!=84:raise ValueError('METRIC_COUNT')
 M={a:{'fp_per_48':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn_per_48':sum(x['fn'] for x in metrics if x['arm']==a)/3,'macro_auroc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a])),'macro_ap':float(np.mean([x['ap'] for x in metrics if x['arm']==a]))} for a in ARMS};c=M['matched_response'];b=M['identity_1nn'];sh=M['wrong_response'];top=M['top_score'];full=M['full8_1nn'];tta=M['tta_four'];n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='matched_response')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='identity_1nn') for cl in cfg['config']['classes'])
 gates={'fn_vs_identity':c['fn_per_48']<=b['fn_per_48']-1,'fp_vs_identity':c['fp_per_48']<=b['fp_per_48']+1,'fn_vs_wrong':c['fn_per_48']<=sh['fn_per_48']-1,'fp_vs_wrong':c['fp_per_48']<=sh['fp_per_48']+.5,'fn_vs_top':c['fn_per_48']<=top['fn_per_48']+1,'fp_vs_top':c['fp_per_48']<=top['fp_per_48']+1,'auroc_vs_top':c['macro_auroc']>=top['macro_auroc'],'fn_vs_full8':c['fn_per_48']<=full['fn_per_48']+1,'fp_vs_full8':c['fp_per_48']<=full['fp_per_48']+1,'fn_vs_tta':c['fn_per_48']<=tta['fn_per_48']+1,'fp_vs_tta':c['fp_per_48']<=tta['fp_per_48']+1,'auroc_vs_identity':c['macro_auroc']>=b['macro_auroc'],'auroc_vs_wrong':c['macro_auroc']>=sh['macro_auroc'],'ap_vs_identity':c['macro_ap']>=b['macro_ap'],'ap_vs_wrong':c['macro_ap']>=sh['macro_ap'],'two_classes_fn_improve':n>=2}
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/summary.json',{'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET','gates':gates,'mean_metrics':M,'identity_replay_rows':len(old),'identity_replay_max_abs_error':replay,'classes_with_fn_improvement':n,'scope':'Exposed development images; seeds share queries. Interventions can introduce seams and alter global feature context; response is not proof of causal defect removal. Single wrong-source shift is not a randomization test; no pixel localization, independent confirmation or novelty claim.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
