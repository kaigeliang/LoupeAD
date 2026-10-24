"""Predeclared grouped cross-validation of one normal-only nuisance model."""
import sys,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main(scores,out):
    plan=read(ROOT/'research/outputs/course_p3_brightness_probe_v1/plan.json')
    receipt=read(scores/'receipt.json');assert receipt['status']=='NORMAL_PROBE_SEALED'
    assert receipt['plan_sha256']==sha(ROOT/'research/outputs/course_p3_brightness_probe_v1/plan.json')
    for n,h in receipt['artifacts'].items():assert sha(scores/n)==h
    assert not out.exists();out.mkdir(parents=True)
    prior={(r['configuration'],r['image']):r for r in gz(CM/'scores/primary.json.gz')}
    rows=read(scores/'scores.json');assert len(rows)==1800
    folds={i:j%5 for cls,ids in plan['normal_ids'].items() for j,i in enumerate(sorted(ids,key=lambda i:hashlib.sha256(('brightness-probe-v1|'+i).encode()).hexdigest()))}
    details=[];summary=[];models=[]
    for cls,ids in plan['normal_ids'].items():
        for seed in SEEDS:
            rr=sorted([r for r in rows if r['class_name']==cls and r['seed']==seed],key=lambda r:(r['image'],r['condition']))
            assert len(rr)==100 and {r['image'] for r in rr}==set(ids)
            x=np.array([r['changed_luminance']-r['clean_luminance'] for r in rr]);y=np.array([r['scores']['E_mean']-prior[f'ad_common448_k4_s{seed}',r['image']]['scores']['E_mean'] for r in rr]);group=np.array([folds[r['image']] for r in rr]);pred=np.zeros(len(rr));betas=[]
            for fold in range(5):
                train=group!=fold;test=~train;assert train.sum()==80 and test.sum()==20
                beta=float(x[train]@y[train]/(x[train]@x[train]));betas.append(beta);pred[test]=beta*x[test]
                models.append(dict(class_name=cls,seed=seed,fold=fold,beta=beta,train_images=40,heldout_images=10))
            stable=all(b>0 for b in betas) or all(b<0 for b in betas)
            for i,r in enumerate(rr):details.append(dict(class_name=cls,seed=seed,image=r['image'],condition=r['condition'],fold=int(group[i]),delta_luminance=x[i],delta_score=y[i],predicted_delta=pred[i],residual=y[i]-pred[i]))
            for cond in ('dim_070','bright_130'):
                mask=np.array([r['condition']==cond for r in rr]);before=y[mask];after=(y-pred)[mask];mae=float(np.abs(before).mean());res=float(np.abs(after).mean());ratio=res/max(mae,1e-12)
                summary.append(dict(class_name=cls,seed=seed,condition=cond,mean_delta=float(before.mean()),median_delta=float(np.median(before)),positive_fraction=float((before>0).mean()),uncorrected_MAE=mae,OOF_residual_MAE=res,residual_ratio=ratio,OOF_median_residual=float(np.median(after)),fold_beta_min=min(betas),fold_beta_max=max(betas),fold_sign_stable=stable,passes=bool(stable and ratio<=.75)))
    table(out/'paired_responses.csv',details);table(out/'normal_cv.csv',summary);table(out/'fold_models.csv',models)
    passed={c:all(r['passes'] for r in summary if r['class_name']==c) for c in plan['normal_ids']}
    save(out/'receipt.json',dict(status='NORMAL_CV_COMPLETE',model='delta_score=beta*delta_luminance; zero intercept; class/seed same algorithm',all_classes_pass=all(passed.values()),class_pass=passed,gate='every class/seed/direction: OOF MAE <= .75 original MAE; slope sign stable across five folds',rows=1800,normal_only=True,test_reads=0,correction_promoted=False,effect_on_recall='NOT_EVALUATED',source_sha256=sha(Path(__file__)),plan_sha256=sha(ROOT/'research/outputs/course_p3_brightness_probe_v1/plan.json'),score_receipt_sha256=sha(scores/'receipt.json'),artifacts={p.name:sha(p) for p in out.iterdir()}))
    print(json.dumps({'class_pass':passed,'all_classes_pass':all(passed.values())},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
