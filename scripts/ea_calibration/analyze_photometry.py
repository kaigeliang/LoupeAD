"""Normal-only correlations; not a fitted correction or validation result."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
from scipy.stats import spearmanr
out=OUT/'regression_diagnosis01'
photo={r['image']:r for r in csv.DictReader((out/'normal_photometry.csv').open())}
params=read(CM/'parameters/primary.json');old={(r['configuration'],r['image']):r for r in gz(CM/'scores/primary.json.gz')};new=read(OUT/'scores02/scores.json');rows=[]
for cid,cc in params.items():
 seed=int(cid.split('_s')[-1])
 for cls,p in cc.items():
  groups={'fit50':[old[cid,i] for i in p['normal_fit']], 'old50':[old[cid,i] for i in p['normal_threshold']], 'extra153':[r for r in new if r['class_name']==cls and r['seed']==seed and r['role']=='additional_threshold']}
  groups['pooled203']=groups['old50']+groups['extra153']
  for group,rr in groups.items():
   scores=np.array([r['scores']['E_mean'] for r in rr]);tail=scores>=np.sort(scores)[int(np.ceil(.96*len(rr)))-1]
   for feature in ('luminance_mean','luminance_std','bright_clipped_fraction'):
    x=np.array([float(photo[r['image']][feature]) for r in rr]);corr=spearmanr(x,scores).statistic
    rows.append(dict(class_name=cls,seed=seed,group=group,n=len(rr),feature=feature,spearman_E_mean=float(corr) if np.isfinite(corr) else None,median=float(np.median(x)),tail_median=float(np.median(x[tail])),rest_median=float(np.median(x[~tail]))))
table(out/'normal_photometry_summary.csv',rows)
save(out/'photometry_receipt.json',dict(status='NORMAL_ONLY_DESCRIPTIVE',images=len(photo),encoder_forwards=0,correction_fitted=False,causality='cross-sectional correlations do not establish response to brightness intervention',inputs={str(p.relative_to(ROOT)):sha(p) for p in [out/'normal_photometry.csv',CM/'parameters/primary.json',CM/'scores/primary.json.gz',OUT/'scores02/scores.json']},source_sha256=sha(Path(__file__)),extractor_sha256=sha(ROOT/'scripts/ea_calibration/normal_photometry.py'),summary_sha256=sha(out/'normal_photometry_summary.csv')))
for c in ('candle','fryum','capsules'):
 print(c,[(r['seed'],r['group'],r['feature'],round(r['spearman_E_mean'],3) if r['spearman_E_mean'] is not None else None) for r in rows if r['class_name']==c and r['group']=='pooled203'])
