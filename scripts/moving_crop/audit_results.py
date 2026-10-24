"""Portable independent image/threshold replay and score-seal authentication."""
from pathlib import Path
import sys,json,importlib.util,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'research/outputs/p3_crop_boundary_v1';P=E/'moving_v1';OLD=E/'evidence/crop6_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=P/'evaluation_results';result=read(out/'receipt.json');rows=read(out/'metrics.json');numeric=read(out/'numeric_checks.json')
    assert len(rows)==len(numeric)==168
    spec=importlib.util.spec_from_file_location('independent_frozen_rank',OLD/'evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    idx=read(P/'run_results/index.json');gts=read(OLD/'evaluation/index.json');truth={(r['image'],r['condition']):r['label'] for r in gts}
    seal=read(P/'run_results/score_receipt.json')
    for f in (P/'run_results').iterdir():
        if f.name in seal['artifacts']:assert sha(f)==seal['artifacts'][f.name]
    checks=0;maxerr=0
    for seed in (17,29,43):
        oldscore=read(OLD/f'groups/chewinggum_s{seed}/scores.json');oldparam=read(OLD/f'groups/chewinggum_s{seed}/parameters.json')
        score=read(P/f'run_results/scores_s{seed}.json');params=read(P/f'run_results/parameters_s{seed}.json')
        for arm in ('StaticHi','StaticLo','MovingHi','MovingLo'):
            assert np.sort([r['scores'][arm] for r in score[50:100]])[48]==params[arm]['threshold'];checks+=1
        for r in rows:
            if r['seed']!=seed or r['mode']!='end_to_end':continue
            chosen=[i for i,x in enumerate(idx) if x['group']=='test' and x['condition']==r['condition']]
            source=oldscore if r['arm'] in ('W_same_readout','HiFusion','LoFusion') else score
            y=[truth[idx[i]['image'],r['condition']] for i in chosen];v=[source[i]['scores'][r['arm']] for i in chosen]
            measured=ev.detection_metrics(y,v,r['threshold'])
            for k in ('auroc','ap','recall','fpr','TP','FP','FN','TN'):
                err=abs(r[k]-measured[k]);maxerr=max(maxerr,err);assert err<1e-12,(seed,r['condition'],r['arm'],k);checks+=1
    portable=dict(status='PASS',image_metric_and_threshold_checks=checks,max_image_error=maxerr,metric_rows=168,pixel_numeric_pass=all(r['PASS'] for r in numeric),max_bin_delta=max(r['bin_delta'] for r in numeric),max_exact_subset_delta=max(r['subset_exact_delta'] for r in numeric),producer_source_commit=seal['source_commit'],score_receipt_sha256=sha(P/'run_results/score_receipt.json'),evaluation_receipt_sha256=sha(out/'receipt.json'),scope='Independent frozen tie-aware image metrics; pixel qualification authenticated from fresh double-bin/exact-subset checks; does not rerun all raw maps locally')
    (out/'independent_audit.json').write_text(json.dumps(portable,indent=2)+'\n');print(json.dumps(portable,indent=2))
if __name__=='__main__':main()
