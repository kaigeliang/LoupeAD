"""Independent saved-map/count/AP audit; does not replay neural encoder or bootstrap."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base,pred,feature,matching=map(Path,sys.argv[1:5])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
b=json.loads(base.read_text());res=json.loads((pred/'result.json').read_text())
pr=json.loads((pred/'receipt.json').read_text());fr=json.loads((feature/'receipt.json').read_text());mr=json.loads((matching/'receipt.json').read_text())
assert sha(pred/'receipt.json')==res['prediction_receipt_sha256']
pr={x['image']:x for x in pr['records']};fr={x['image']:x for x in fr['records']};mr={x['image']:x for x in mr['records']}
rr={(x['image'],x['arm']):x for x in res['rows']};arms=['april_learned','clip_nn_k4','dino_saved_distance'];checks=0;apchecks=0;maxap=0.
for c in b['cases']:
    f=pred/pr[c['image']]['file'];assert sha(f)==pr[c['image']]['sha256']
    with np.load(f) as z:maps=list(z['maps'])
    f=feature/fr[c['image']]['file'];assert sha(f)==fr[c['image']]['sha256']
    with np.load(f) as z:y=z['gt_fraction'].reshape(-1)>0
    f=matching/mr[c['image']]['file'];assert sha(f)==mr[c['image']]['sha256']
    with np.load(f) as z:maps.append(z['distance'].reshape(32,32))
    for arm,v in zip(arms,maps):
        r=rr[c['image'],arm];v=v.ravel()
        assert float(np.max(v))==r['maximum'];checks+=1
        if y.any():
            assert float(np.max(v[y]))==r['gt_max'];checks+=1
            order=np.argsort(-v,kind='stable');s=v[order];yy=y[order].astype(int)
            ends=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
            hits=np.cumsum(yy)[ends-1];gains=np.diff(np.r_[0,hits])
            ap=float(np.sum(gains*(hits/ends))/y.sum())
            error=abs(ap-r['pixel_ap']);maxap=max(maxap,error);assert error<1e-12;apchecks+=1
# Reconstruct threshold decisions and aggregate via sets rather than saved counts.
for r in res['rows']:
    ns=[n['maximum'] for n in res['rows'] if n['category']==r['category'] and n['arm']==r['arm'] and n['label']==0 and n['fold']!=r['fold']]
    k=min(len(ns),int(np.ceil(.9*(len(ns)+1))))
    cutoff=float(np.partition(np.asarray(ns),k-1)[k-1])
    assert cutoff==r['threshold'] and len(ns)==r['calibration_n']
    assert (r['maximum']>cutoff)==r['alert']
    assert bool(r['label'] and r['gt_max']>cutoff)==r['localized_hit'];checks+=4
for g in res['summaries']:
    rows=[r for r in res['rows'] if (r['category'],r['arm'])==(g['category'],g['arm'])]
    n={r['image'] for r in rows if not r['label']};an={r['image'] for r in rows if r['label']};ps={r['image'] for r in rows if r['persistent_miss']}
    alerts={r['image'] for r in rows if r['alert']};hits={r['image'] for r in rows if r['localized_hit']}
    assert (len(n),len(n&alerts),len(an),len(an&alerts),len(ps),len(ps&hits))==(g['normal_n'],g['fp'],g['abnormal_n'],g['tp'],g['persistent_n'],g['persistent_localized_hits']);checks+=6
point=[];fpr=[]
for cat in sorted({c['category'] for c in b['cases']}):
    groups={g['arm']:g for g in res['summaries'] if g['category']==cat};x=groups['april_learned'];y=groups['clip_nn_k4']
    point.append((x['persistent_localized_hits']-y['persistent_localized_hits'])/x['persistent_n'])
    fpr.append((x['fp']-y['fp'])/x['normal_n'])
assert abs(float(np.mean(point))-res['comparison']['macro_persistent_localized_recall_difference'])<1e-12
assert abs(float(np.mean(fpr))-res['comparison']['macro_normal_fpr_increase'])<1e-12
out=dict(status='PASS',result_sha256=sha(pred/'result.json'),script_sha256=sha(__file__),map_and_decision_checks=checks,independent_tie_group_ap_checks=apchecks,max_ap_error=maxap,
         scope='All3606 maxima/decisions,1800GTmax/AP and18group counts; independent tie-group AP and partition order statistics. Encoder, neural scoring and bootstrap CI not independently rerun.')
(pred/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
