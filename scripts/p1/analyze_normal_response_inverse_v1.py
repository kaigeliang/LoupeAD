"""Normal-only fit/validation transfer gate. No anomaly input or labels."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,sha256,save_json
from normal_response_inverse_v1 import kernel,evaluate,window
P=ROOT/'research/outputs/normal_response_inverse_v1/protocol.json';MODES=('feature','fixed','rematch');ARMS=('raw','gaussian','matched','inverse','shifted_inverse')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);run=ap.parse_args().run;p=json.loads(P.read_text());done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'response_seal.json').read_text());rec=json.loads((run/'responses_manifest.json').read_text())
 if sha256(__file__)!=p['analyzer_sha256'] or sha256(P)!=seal['protocol_sha256'] or sha256(run/'responses_manifest.json')!=seal['manifest_sha256'] or done['forwards']!=448 or done['normal_images']!=64 or len(rec)!=64 or seal['anomaly_images_read']!=0 or seal['gt_masks_read']!=0:raise ValueError('SEAL_OR_SCOPE')
 for r in rec:
  if sha256(run/r['response_path'])!=r['response_sha256']:raise ValueError('RESPONSE_HASH')
 all_predictions=[];class_stats={};kernels={};corr=[];switch=[]
 for cl in p['classes']:
  fit=[r for r in rec if r['class']==cl and r['role']=='fit'];val=[r for r in rec if r['class']==cl and r['role']=='validation'];assert len(fit)==len(val)==8 and not ({r['image'] for r in fit}&{r['image'] for r in val});class_stats[cl]={}
  grids={tuple(r['grid_hw']) for r in fit+val}
  if len(grids)!=1:raise ValueError('CLASS_GRID_VARIANCE')
  grid=next(iter(grids));h,w=grid
  for mode in MODES:
   train=[];test=[];targets=[];testkeys=[];cover=[]
   for r in fit:
    z=np.load(run/r['response_path'])
    for j,e in enumerate(r['edits']):train.append((z[f'{mode}_{j}'],tuple(e['position_yx'])))
   k,train_cover=kernel(train);kernels[f'{cl}_{mode}']=k
   for r in val:
    z=np.load(run/r['response_path'])
    for j,e in enumerate(r['edits']):
     y=z[f'{mode}_{j}'];pos=tuple(e['position_yx']);total=float(y.sum())
     if total<=1e-12:raise ValueError('ZERO_VALIDATION_RESPONSE')
     cover.append(float(window(y,pos).sum()/total));test.append(y);targets.append(pos[0]*w+pos[1]);testkeys.append((r['image'],j))
     if mode=='fixed':
      f=z[f'fixed_{j}'].ravel();g=z[f'rematch_{j}'].ravel();den=float(np.linalg.norm(f)*np.linalg.norm(g));corr.append({'class':cl,'image':r['image'],'edit':j,'cosine':float(np.dot(f,g)/den) if den>1e-12 else 0.});switch.append(e['neighbor_switch_fraction'])
   out=evaluate(k,test,grid);target=np.asarray(targets);acc={arm:float(np.mean(out[arm]==target)) for arm in ARMS};class_stats[cl][mode]={'accuracy':acc,'train_window_fraction_mean':float(np.mean(train_cover)),'validation_window_fraction_mean':float(np.mean(cover)),'column_norm_error':out['column_norm_error'],'shuffled_column_norm_error':out['shuffled_column_norm_error']}
   for i,(path,j) in enumerate(testkeys):all_predictions.append({'class':cl,'mode':mode,'image':path,'edit':j,'target':int(target[i]),**{arm:int(out[arm][i]) for arm in ARMS}})
   print('ANALYZED',cl,mode,'inverse',round(acc['inverse'],4),'raw',round(acc['raw'],4),flush=True)
 if len(all_predictions)!=384 or len(corr)!=128:raise ValueError('PRED_COUNT')
 mean=lambda mode,arm:float(np.mean([class_stats[cl][mode]['accuracy'][arm] for cl in p['classes']]))
 gates={}
 for mode in ('fixed','rematch'):
  gates[f'{mode}_gain_vs_raw']=mean(mode,'inverse')>=mean(mode,'raw')+.05;gates[f'{mode}_gain_vs_shifted']=mean(mode,'inverse')>=mean(mode,'shifted_inverse')+.10;gates[f'{mode}_vs_matched_filter']=mean(mode,'inverse')>=mean(mode,'matched');gates[f'{mode}_three_classes_improve']=sum(class_stats[cl][mode]['accuracy']['inverse']>class_stats[cl][mode]['accuracy']['raw'] for cl in p['classes'])>=3;gates[f'{mode}_min_window_coverage']=min(class_stats[cl][mode]['validation_window_fraction_mean'] for cl in p['classes'])>=.5
 gates['fixed_rematch_cosine']=float(np.median([x['cosine'] for x in corr]))>=.6
 if (run/'analysis').exists():raise ValueError('ANALYSIS_EXISTS')
 (run/'analysis').mkdir();np.savez_compressed(run/'analysis/kernels.npz',**kernels);save_json(run/'analysis/predictions.json',all_predictions);save_json(run/'analysis/response_comparison.json',corr);save_json(run/'analysis/summary.json',{'status':'NORMAL_TRANSFER_GATE_PASSED' if all(gates.values()) else 'NORMAL_TRANSFER_GATE_NOT_MET','gates':gates,'class_stats':class_stats,'median_fixed_rematch_cosine':float(np.median([x['cosine'] for x in corr])),'mean_nearest_index_switch_fraction':float(np.mean(switch)),'kernels_sha256':sha256(run/'analysis/kernels.npz'),'predictions_sha256':sha256(run/'analysis/predictions.json'),'scope':'Synthetic normal-only transfer across different original images and a different edit family, with shared K4 reference seed. Image acquisition group independence unknown. Response maps require both clean and edited image, unlike a real anomaly map. No real defect, segmentation, confirmation, or novelty conclusion.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
