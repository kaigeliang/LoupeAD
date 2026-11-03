"""Evaluate sealed learned heads on development labels and prior frozen GT grids."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,save_json,sha256

ARMS=('baseline','rotation_control','linear','shuffled_mlp','paste_mlp')

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);args=p.parse_args();run=args.run.resolve();oldrun=args.previous_run.resolve()
 planpath=ROOT/'research/outputs/pixel_paste_head_v1/protocol.json';plan=json.loads(planpath.read_text())
 if sha256(__file__)!=plan['analyzer_sha256']:raise ValueError('ANALYZER_HASH_MISMATCH')
 for name,h in plan['input_sha256'].items():
  if sha256(ROOT/name)!=h:raise ValueError('INPUT_HASH_MISMATCH')
 seal=json.loads((run/'scoring_seal.json').read_text());done=json.loads((run/'completion.json').read_text());cfg=json.loads((run/'run_config.json').read_text())
 if cfg['protocol_sha256']!=sha256(planpath):raise ValueError('CONFIG_PROTOCOL_MISMATCH')
 if done['forward_images']!=480 or done['training_updates']!=14400 or done['score_rows']!=3360 or done['training_groups']!=36 or done['map_files']!=864:raise ValueError('COUNT_MISMATCH')
 for fname,key in [('scores.json','scores_sha256'),('training.json','training_sha256'),('interventions.json','interventions_sha256'),('fit_stats_manifest.json','fit_stats_manifest_sha256'),('map_manifest.json','map_manifest_sha256')]:
  if sha256(run/fname)!=seal[key]:raise ValueError('SEAL_MISMATCH')
 scores=json.loads((run/'scores.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());models=json.loads((run/'training.json').read_text())
 for x in maps:
  if sha256(run/x['path'])!=x['sha256']:raise ValueError('MAP_HASH_MISMATCH')
 for x in models:
  if sha256(run/x['model_path'])!=x['model_sha256']:raise ValueError('MODEL_HASH_MISMATCH')
 labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};groups=collections.defaultdict(list)
 for row in scores:groups[(row['class_name'],row['seed'],row['arm'])].append(row)
 metrics=[]
 for (cls,seed,arm),group in sorted(groups.items()):
  cal=sorted(x['score'] for x in group if x['role']=='calibration');dev=[x for x in group if x['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_SIZE_MISMATCH')
  y=np.array([labels[x['image']] for x in dev]);v=np.array([x['score'] for x in dev]);pred=v>cal[-1]
  metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':float(cal[-1]),'auroc':float(roc_auc_score(y,v)),'ap':float(average_precision_score(y,v)),'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum())})
 prev=json.loads((ROOT/plan['baseline_patch_metrics_path']).read_text());base={(x['class'],x['seed'],x['image']):x for x in prev if x['k']==4 and x['status']=='OK'}
 if len(base)!=144:raise ValueError('BASE_GRID_COUNT')
 grid_metrics=[];mask_mismatches=0
 for x in maps:
  if not labels[x['image']]:continue
  token=hashlib.sha256(x['image'].encode()).hexdigest()[:16];gt=np.load(oldrun/f'gt_{token}.npz')['occupancy'].ravel()>0
  prev_map=np.load(oldrun/x['class']/f"seed{x['seed']}"/'k4'/f'{token}.npz')['global_1nn'];new=np.load(run/x['path']);mask=new['keep_mask'].ravel().astype(bool)
  if len(gt)!=len(prev_map) or len(gt)!=len(new['score']) or not gt.any() or gt.all():raise ValueError('GT_GRID_MISMATCH')
  mask_mismatches+=int(np.sum((prev_map!=0)!=mask))
  if int(gt.sum())!=base[(x['class'],x['seed'],x['image'])]['positive_cells']:raise ValueError('GT_COUNT_MISMATCH')
  grid_metrics.append({'class':x['class'],'seed':x['seed'],'image':x['image'],'arm':x['arm'],'grid_ap':float(average_precision_score(gt,new['score'])),'baseline_grid_ap':base[(x['class'],x['seed'],x['image'])]['global_1nn_ap']})
 if len(grid_metrics)!=432 or mask_mismatches:raise ValueError(f'GRID_OR_MASK_MISMATCH:{mask_mismatches}')
 cls=sorted({x['class'] for x in metrics});delta={}
 for c in cls:
  mm=[x for x in metrics if x['class']==c];g=[x for x in grid_metrics if x['class']==c and x['arm']=='paste_mlp'];avg=lambda a,k:float(np.mean([x[k] for x in mm if x['arm']==a]))
  delta[c]={'auroc_mlp_minus_base':avg('paste_mlp','auroc')-avg('baseline','auroc'),'fp_mlp_minus_base':avg('paste_mlp','fp')-avg('baseline','fp'),'fn_mlp_minus_base':avg('paste_mlp','fn')-avg('baseline','fn'),
            'grid_ap_mlp_minus_base':float(np.mean([x['grid_ap']-x['baseline_grid_ap'] for x in g]))}
 total=lambda a,k:sum(x[k] for x in metrics if x['arm']==a)/3
 fp={a:total(a,'fp') for a in ARMS};fn={a:total(a,'fn') for a in ARMS};auc={a:float(np.mean([x['auroc'] for x in metrics if x['arm']==a])) for a in ARMS}
 dv=list(delta.values());good=(fn['paste_mlp']<=fn['rotation_control']+1 and fp['paste_mlp']<=fp['rotation_control']+1 and fn['paste_mlp']<=fn['baseline']-1 and fp['paste_mlp']<=fp['baseline']+1 and auc['paste_mlp']>=auc['baseline']-.02 and np.mean([x['grid_ap_mlp_minus_base'] for x in dv])>=-.02 and max(x['fn_mlp_minus_base'] for x in dv)<=3 and
 all(fn['paste_mlp']<=fn[a]+1 and fp['paste_mlp']<=fp[a]+1 for a in ('linear','shuffled_mlp')))
 summary={'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET','class_deltas':delta,'mean_fp_per_48':fp,'mean_fn_per_48':fn,'macro_auroc':auc,
          'scope':'Development-only, three training seeds are paired with reference-seed baselines but query images repeat. Pixel paste is synthetic supervision. Saved GT grids and old baseline reused; grid AP is not pixel AP or AUPRO. Checkpoints/thresholds fixed before real anomaly labels; adaptive development search remains.'}
 if (run/'analysis').exists():raise ValueError('ANALYSIS_EXISTS')
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/grid_metrics.json',grid_metrics);save_json(run/'analysis/summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
