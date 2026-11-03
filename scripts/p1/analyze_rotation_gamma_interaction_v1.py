"""Predeclared interaction gate on sealed scores, read development labels only now."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
P=ROOT/'research/outputs/rotation_gamma_interaction_v1/protocol.json';ARMS=('rotation','rotation_full32','avg12','brightness','interaction_add','interaction_shuffle','rotation_dispersion','brightness_dispersion','simple_max','interaction_only')
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();protocol=json.loads(P.read_text());seal=json.loads((run/'scoring_seal.json').read_text())
 if sha256(__file__)!=protocol['analyzer_sha256'] or seal['protocol_sha256']!=sha256(P) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['labels_used_in_fitting_or_scoring']:raise ValueError('SEAL_OR_ANALYZER_PIN')
 rows=json.loads((run/'scores.json').read_text());labels={x['image']:int(x['label']=='anomaly') for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};groups=collections.defaultdict(list)
 if len(rows)!=6720:raise ValueError('ROW_COUNT')
 for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[]
 for (cls,seed,arm),rs in sorted(groups.items()):
  cal=[r['score'] for r in rs if r['partition']=='cal16' or (arm=='rotation_full32' and r['partition']=='fit16')];dev=[r for r in rs if r['role']=='development_query'];expected=32 if arm=='rotation_full32' else 16
  if len(cal)!=expected or len(dev)!=24:raise ValueError('GROUP_SIZE')
  threshold=max(cal);y=np.asarray([labels[r['image']] for r in dev]);s=np.asarray([r['score'] for r in dev]);metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':threshold,'fp':int(((y==0)&(s>threshold)).sum()),'fn':int(((y==1)&(s<=threshold)).sum()),'auroc':float(roc_auc_score(y,s)),'image_ap':float(average_precision_score(y,s))})
 prior=json.loads((ROOT/'research/outputs/rotation_gamma_tta_v1/attempt01/analysis/metrics.json').read_text());old={(x['class'],x['seed']):x for x in prior if x['arm']=='rotation'};new={(x['class'],x['seed']):x for x in metrics if x['arm']=='rotation_full32'}
 if old.keys()!=new.keys() or len(old)!=12:raise ValueError('OLD_GROUPS')
 olderr=max(abs(old[k][x]-new[k][x]) for k in old for x in ('threshold','auroc','image_ap'))
 if olderr>1e-12 or any(old[k]['fp']!=new[k]['fp'] or old[k]['fn']!=new[k]['fn'] for k in old):raise ValueError('OLD_32_CALIBRATION_PARITY')
 means={}
 for arm in ARMS:
  z=[m for m in metrics if m['arm']==arm]
  if len(z)!=12:raise ValueError('METRIC_GROUPS')
  means[arm]={'fp_per_48':sum(x['fp'] for x in z)/3,'fn_per_48':sum(x['fn'] for x in z)/3,'macro_auroc':float(np.mean([x['auroc'] for x in z])),'macro_image_ap':float(np.mean([x['image_ap'] for x in z]))}
 c=means['interaction_add'];r=means['rotation'];s=means['interaction_shuffle'];v=means['avg12'];m=means['simple_max'];f=means['rotation_full32'];classes=protocol['classes'];improved=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='interaction_add')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='rotation') for cl in classes)
 gates={'fn_gain_vs_rot16':c['fn_per_48']<=r['fn_per_48']-1,'fp_vs_rot16':c['fp_per_48']<=r['fp_per_48']+1,'fn_gain_vs_shuffle':c['fn_per_48']<=s['fn_per_48']-1,'fp_vs_shuffle':c['fp_per_48']<=s['fp_per_48']+.5,'fn_vs_avg12':c['fn_per_48']<=v['fn_per_48']+1,'fp_vs_avg12':c['fp_per_48']<=v['fp_per_48']+1,'fn_vs_max':c['fn_per_48']<=m['fn_per_48']+1,'fp_vs_max':c['fp_per_48']<=m['fp_per_48']+1,'fn_vs_rot32':c['fn_per_48']<=f['fn_per_48']+1,'fp_vs_rot32':c['fp_per_48']<=f['fp_per_48']+1,'auroc_vs_rot16':c['macro_auroc']>=r['macro_auroc'],'ap_vs_rot16':c['macro_image_ap']>=r['macro_image_ap'],'two_classes_fn_improve':improved>=2}
 out=run/'analysis';save_json(out/'metrics.json',metrics);save_json(out/'summary.json',{'status':'INTERACTION_SCREEN_QUALIFIED' if all(gates.values()) else 'INTERACTION_SCREEN_CRITERIA_NOT_MET','gates':gates,'mean_metrics':means,'classes_improved_fn':improved,'previous_rotation32_metric_max_abs':olderr,'scope':'Exploratory, adaptive post-TTA development screen; same 96 exposed queries reused in all seeds; 16 calibration normals yield coarse thresholds, not FPR guarantee. Gamma is digital tonal change, no physical lighting intervention. Prior augmentation-consistency work exists; no established novelty, localization, method effectiveness or independent confirmation.'});print(json.dumps(json.loads((out/'summary.json').read_text()),indent=2))
if __name__=='__main__':main()
