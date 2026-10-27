"""Fixed image and original-mask joint-component evaluation on exposed MVTec dev."""
import argparse,collections,hashlib,json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter,label
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,save_json,sha256

ARMS=('single','view90','view180','view270','two_mean','score_mean','aligned_mean')
def resized_map(grid,hw):
 h,w=map(int,hw);a=cv2.resize(np.asarray(grid,dtype=np.float32).reshape(h,w),(w*14,h*14),interpolation=cv2.INTER_LINEAR)
 return gaussian_filter(a.astype(np.float64),sigma=4.0)

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
 planpath=ROOT/'research/outputs/mvtec_rotation_expanded_v1/protocol.json';plan=json.loads(planpath.read_text())
 if sha256(__file__)!=plan['analyzer_sha256']:raise ValueError('ANALYZER_HASH_MISMATCH')
 for n,h in plan['input_sha256'].items():
  if sha256(ROOT/n)!=h:raise ValueError('INPUT_HASH_MISMATCH')
 done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text())
 if done['forward_images']!=9076 or done['score_rows']!=40509 or done['map_files']!=5787 or done['distance_checks']!=60 or cfg['protocol_sha256']!=sha256(planpath) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['map_manifest_sha256']!=sha256(run/'map_manifest.json') or seal['development_gt_masks_read'] or seal['development_labels_used_in_scoring']:raise ValueError('INCOMPLETE_OR_UNSEALED')
 sel=json.loads((ROOT/plan['selection_path']).read_text());labels={x['image']:bool(x['label']) for x in sel['samples']};items={x['image']:x for x in sel['samples']};rows=json.loads((run/'scores.json').read_text());manifest=json.loads((run/'map_manifest.json').read_text());
 if len(manifest)!=5787:raise ValueError('MAP_COUNT_MISMATCH')
 for item in manifest:
  if sha256(run/item['path'])!=item['sha256']:raise ValueError('MAP_HASH_MISMATCH')
 maps={(x['class'],x['seed'],x['image']):x for x in manifest}
 if len(maps)!=len(manifest):raise ValueError('MAP_ID_DUPLICATE')
 groups=collections.defaultdict(list)
 for r in rows:groups[(r['class_name'],r['seed'],r['arm'])].append(r)
 metrics=[];decisions={};pixel_tau={}
 for (cls,seed,arm),g in sorted(groups.items()):
  cal=sorted(r['score'] for r in g if r['role']=='calibration');dev=[r for r in g if r['role']=='development_query']
  if len(cal)!=20 or len(dev)!=len(sel['classes'][cls]['queries']):raise ValueError('GROUP_MISMATCH')
  y=np.array([labels[r['image']] for r in dev]);s=np.array([r['score'] for r in dev]);pred=s>cal[-1]
  metrics.append({'class':cls,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),
                  'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum()),'normal_count':int((~y).sum()),'anomaly_count':int(y.sum()),'threshold':float(cal[-1])})
  decisions[(cls,seed,arm)]={r['image']:bool(v) for r,v in zip(dev,pred)}
 for cls in sel['classes']:
  for seed in (17,29,43):
   vals=[]
   for image in sel['classes'][cls]['calibration']:
    m=np.load(run/maps[(cls,seed,image)]['path']);vals.append(float(resized_map(m['single'],m['grid_hw']).max()))
   pixel_tau[(cls,seed)]=max(vals)
 component_records=[];data_root=Path(plan['data_root']);mask_reads=0
 for item in sel['samples']:
  if item['role']!='development_query' or not item['label']:continue
  path=data_root/item['mask']
  if sha256(path)!=item['mask_sha256']:raise ValueError('GT_MASK_SHA_MISMATCH')
  raw=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
  if raw is None or not np.any(raw):raise ValueError('GT_READ_FAIL')
  mask=raw>0;lab,n=label(mask,np.ones((3,3),dtype=np.uint8));ids=np.arange(1,n+1);area=np.bincount(lab.ravel())[1:];small_ids=ids[area*(448**2)/(mask.shape[0]*mask.shape[1])<=196]
  if len(small_ids)==0:small_ids=np.array([],dtype=int)
  for seed in (17,29,43):
   m=np.load(run/maps[(item['class'],seed,item['image'])]['path']);hw=m['grid_hw'];rh,rw=map(int,m['resized_hw']);gh,gw=map(int,hw)
   if tuple(m['original_wh'])!=(mask.shape[1],mask.shape[0]):raise ValueError('GT_GEOMETRY_MISMATCH')
   score=resized_map(m['single'],hw);canvas=np.zeros((rh,rw),dtype=np.float64);canvas[:gh*14,:gw*14]=score
   native=cv2.resize(canvas,(mask.shape[1],mask.shape[0]),interpolation=cv2.INTER_LINEAR);hit=native>pixel_tau[(item['class'],seed)]
   covered=np.bincount(lab.ravel(),weights=hit.ravel().astype(np.uint8),minlength=n+1)[1:]
   small_hit=int(np.sum(covered[small_ids-1]>=.1*area[small_ids-1])) if len(small_ids) else 0
   alerts={arm:decisions[(item['class'],seed,arm)][item['image']] for arm in ('single','two_mean','score_mean','aligned_mean')}
   component_records.append({'class':item['class'],'seed':seed,'image':item['image'],'total_components':int(n),'small_components':int(len(small_ids)),
                            'small_components_pixel_hit':small_hit,'pixel_threshold':pixel_tau[(item['class'],seed)],'alerts':alerts})
  mask_reads+=1
 if mask_reads!=1210 or len(component_records)!=3630:raise ValueError('GT_COUNT_MISMATCH')
 classes=list(sel['classes']);out={}
 for cls in classes:
  mm=[x for x in metrics if x['class']==cls];avg=lambda arm,k:float(np.mean([x[k] for x in mm if x['arm']==arm]));
  base_fp=avg('single','fp')/next(x['normal_count'] for x in mm);base_recall=1-avg('single','fn')/next(x['anomaly_count'] for x in mm)
  alt_fp=avg('score_mean','fp')/next(x['normal_count'] for x in mm);alt_recall=1-avg('score_mean','fn')/next(x['anomaly_count'] for x in mm)
  out[cls]={'auroc_delta':avg('score_mean','auroc')-avg('single','auroc'),'fpr_delta':alt_fp-base_fp,'recall_delta':alt_recall-base_recall}
  groups=[r for r in component_records if r['class']==cls];den=sum(r['small_components'] for r in groups)
  out[cls]['small_components_repeated_seeds']=den
  for arm in ('single','two_mean','score_mean','aligned_mean'):
   out[cls]['small_joint_recall_'+arm]=sum(r['small_components_pixel_hit']*int(r['alerts'][arm]) for r in groups)/den if den else None
 macro=lambda field:float(np.mean([v[field] for v in out.values()]));small=[v for v in out.values() if v['small_components_repeated_seeds']>0]
 small_delta=float(np.mean([v['small_joint_recall_score_mean']-v['small_joint_recall_single'] for v in small])) if small else None
 seed_gains=[]
 for seed in (17,29,43):
  d=[]
  for cls in classes:
   g=[x for x in metrics if x['class']==cls and x['seed']==seed];a={x['arm']:x for x in g};d.append((a['single']['fn']-a['score_mean']['fn'])/a['single']['anomaly_count'])
  seed_gains.append(float(np.mean(d)))
 qualified=(macro('recall_delta')>=.01 and macro('fpr_delta')<=.01 and macro('auroc_delta')>=-.005 and small_delta is not None and len(small)>=10 and small_delta>=-.02 and min(v['recall_delta'] for v in out.values())>=-.10 and sum(v>0 for v in seed_gains)>=2)
 summary={'status':('INCONCLUSIVE_SMALL_COMPONENT_COVERAGE' if len(small)<10 else ('DEVELOPMENT_GATE_MET' if qualified else 'DEVELOPMENT_GATE_NOT_MET')),'per_class':out,
          'macro_recall_delta':macro('recall_delta'),'macro_fpr_delta':macro('fpr_delta'),'macro_auroc_delta':macro('auroc_delta'),
          'macro_small_joint_recall_delta':small_delta,'classes_with_small_components':len(small),'seed_macro_recall_deltas':seed_gains,
          'scope':'Historically exposed MVTec development only, original score map retained for all joint component gates. 96 prior screening queries excluded by path, but historical project/test exposure and group independence remain. Small GT component coverage at original size is not full pixel AP/AUPRO; three seeds reuse images.'}
 if (run/'analysis').exists():raise ValueError('ANALYSIS_EXISTS')
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/components.json',component_records);save_json(run/'analysis/summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
