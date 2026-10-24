"""Produce all fixed thresholds from normal-only exports before evaluation."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main(scores,out):
    check();r=read(scores/'receipt.json');assert r['status']=='NORMAL_SCORES_SEALED'
    for n,h in r['artifacts'].items():assert sha(scores/n)==h
    assert not out.exists();out.mkdir(parents=True)
    params=read(CM/'parameters/primary.json');old=gz(CM/'scores/primary.json.gz');oldidx={(r['configuration'],r['image']):r for r in old};new=read(scores/'scores.json');newidx={(r['class_name'],r['seed'],r['image']):r for r in new if r['role']=='additional_threshold'}
    budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json');thresholds={};details=[]
    for cid,classes in params.items():
        seed=int(cid.split('_s')[-1])
        for cls,p in classes.items():
            tag=f'{cls}_{seed}';thresholds[tag]={}
            ids=p['normal_threshold'];extra=budget['classes'][cls]['additional_threshold_ids'];assert len(ids)==50 and len(extra)==153 and not set(ids)&set(extra)
            for arm in p['thresholds']:
                before=[oldidx[cid,i]['scores'][arm] for i in ids];after=before+[newidx[cls,seed,i]['scores'][arm] for i in extra]
                tau50=rank_threshold(before,49);assert tau50==p['thresholds'][arm]
                thresholds[tag][arm]=dict(n50_rank49=tau50,n203_rank196=rank_threshold(after,196),n203_rank194_secondary=rank_threshold(after,194))
                details.append(dict(class_name=cls,seed=seed,arm=arm,**thresholds[tag][arm]))
    save(out/'thresholds.json',thresholds);table(out/'thresholds.csv',details)
    save(out/'receipt.json',dict(status='THRESHOLDS_SEALED_BEFORE_EVALUATION',plan_sha256=sha(OUT/'plan.json'),score_receipt_sha256=sha(scores/'receipt.json'),new_threshold_count=len(details)*2,test_score_sha256=sha(AF/'scores.json.gz'),test_score_updates=0,GT_reads=0,artifacts={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
