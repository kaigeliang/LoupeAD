"""Independent response-kernel, sampled inverse and gate arithmetic audit."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from common import sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);run=p.parse_args().run;rec=json.loads((run/'responses_manifest.json').read_text());pred=json.loads((run/'analysis/predictions.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());stored=np.load(run/'analysis/kernels.npz');modes=('feature','fixed','rematch');arms=('raw','gaussian','matched','inverse','shifted_inverse');classes=sorted({r['class'] for r in rec});lookup={(x['class'],x['mode'],x['image'],x['edit']):x for x in pred};maxerr=0.;samples=0
for cl in classes:
 fit=[x for x in rec if x['class']==cl and x['role']=='fit'];val=[x for x in rec if x['class']==cl and x['role']=='validation'];assert len(fit)==len(val)==8 and not ({r['image'] for r in fit}&{r['image'] for r in val});h,w=fit[0]['grid_hw'];n=h*w
 for mode in modes:
  windows=[]
  for r in fit:
   z=np.load(run/r['response_path']);assert sha256(run/r['response_path'])==r['response_sha256']
   for j,e in enumerate(r['edits']):
    y=z[f'{mode}_{j}'].astype(np.float64);cy,cx=e['position_yx'];windows.append(y[cy-4:cy+5,cx-4:cx+5]/y.sum())
  k=np.mean(windows,axis=0).astype(np.float32);maxerr=max(maxerr,float(np.max(np.abs(k-stored[f'{cl}_{mode}']))))
  # Independent full response matrix by output-minus-input index broadcasting.
  yx=np.indices((h,w));ys=yx[0].ravel();xs=yx[1].ravel();dy=ys[:,None]-ys[None,:];dx=xs[:,None]-xs[None,:];valid=(abs(dy)<=4)&(abs(dx)<=4);K=np.zeros((n,n),np.float32);K[valid]=k[(dy[valid]+4),(dx[valid]+4)];K/=np.linalg.norm(K,axis=0,keepdims=True);order=np.roll(np.arange(n).reshape(h,w),(h//2,w//2),axis=(0,1)).ravel();W=K[:,order];Y=[];actual=[]
  for r in val[:2]:
   z=np.load(run/r['response_path']);assert sha256(run/r['response_path'])==r['response_sha256']
   for j,e in enumerate(r['edits']):Y.append(z[f'{mode}_{j}'].ravel());actual.append(lookup[cl,mode,r['image'],j]);assert actual[-1]['target']==e['position_yx'][0]*w+e['position_yx'][1]
  Y=np.stack(Y,axis=1).astype(np.float32);Y/=np.linalg.norm(Y,axis=0,keepdims=True)
  def inverse(B):
   step=1./(float(np.max(np.sum(np.abs(B),axis=0))*np.max(np.sum(np.abs(B),axis=1)))+.1);x=np.zeros_like(Y)
   for _ in range(20):x=np.maximum(x+step*(B.T@(Y-B@x)-.1*x),0.)
   return x
  out={'raw':np.argmax(Y,axis=0),'gaussian':np.asarray([np.argmax(gaussian_filter(Y[:,i].reshape(h,w),1.)) for i in range(Y.shape[1])]),'matched':np.argmax(K.T@Y,axis=0),'inverse':np.argmax(inverse(K),axis=0),'shifted_inverse':np.argmax(inverse(W),axis=0)}
  for j,row in enumerate(actual):
   for arm in arms:assert int(out[arm][j])==row[arm]
  samples+=len(actual)
assert len(pred)==384 and len(rec)==64 and samples==96 and maxerr<1e-7
for cl in classes:
 for mode in modes:
  xs=[x for x in pred if x['class']==cl and x['mode']==mode];assert len(xs)==32
  for arm in arms:assert abs(np.mean([x[arm]==x['target'] for x in xs])-summary['class_stats'][cl][mode]['accuracy'][arm])<1e-12
mean=lambda mode,arm:float(np.mean([summary['class_stats'][cl][mode]['accuracy'][arm] for cl in classes]));gates={}
for mode in ('fixed','rematch'):
 gates[f'{mode}_gain_vs_raw']=mean(mode,'inverse')>=mean(mode,'raw')+.05;gates[f'{mode}_gain_vs_shifted']=mean(mode,'inverse')>=mean(mode,'shifted_inverse')+.10;gates[f'{mode}_vs_matched_filter']=mean(mode,'inverse')>=mean(mode,'matched');gates[f'{mode}_three_classes_improve']=sum(summary['class_stats'][cl][mode]['accuracy']['inverse']>summary['class_stats'][cl][mode]['accuracy']['raw'] for cl in classes)>=3;gates[f'{mode}_min_window_coverage']=min(summary['class_stats'][cl][mode]['validation_window_fraction_mean'] for cl in classes)>=.5
gates['fixed_rematch_cosine']=summary['median_fixed_rematch_cosine']>=.6;assert gates==summary['gates'] and summary['status']==('NORMAL_TRANSFER_GATE_PASSED' if all(gates.values()) else 'NORMAL_TRANSFER_GATE_NOT_MET')
save_json(run/'analysis/independent_audit.json',{'status':'PASS','input_images':len(rec),'saved_predictions':len(pred),'sampled_independent_inverse_predictions':samples,'kernels':len(classes)*len(modes),'gate_checks':len(gates),'max_kernel_error':maxerr,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Recomputed normal-fit kernels, 96 inverse/control predictions, all reported accuracies and gate logic from stored responses. Did not re-encode images, rebuild response tensors, independently calculate window coverage/cosine or prove absence of source-group overlap.'});print('AUDIT_PASS',len(pred),'predictions',samples,'independent inverse samples',len(gates),'gates')
