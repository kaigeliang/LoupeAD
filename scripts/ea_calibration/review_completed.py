"""Verify every paired decision against raw frozen scores, not evaluation rows."""
import sys,csv,gzip,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main():
    check();checks=0
    for folder in ('scores02','thresholds02','evaluation03'):
        rr=read(OUT/folder/'receipt.json')
        for n,h in rr['artifacts'].items():assert sha(OUT/folder/n)==h;checks+=1
    ss={(r['class_name'],str(r['seed']),r['condition'],r['image']):r for r in gz(AF/'scores.json.gz') if r['role']=='test'}
    truth={r['image']:r['label'] for r in read(ROOT/'research/outputs/course_p1p2/manifest.json')['samples'] if r['role']=='test'}
    with gzip.open(AF/'components.csv.gz','rt') as f:hit={(r['class_name'],r['seed'],r['condition'],r['image'],r['arm']):int(r['gt_any_hit']) for r in csv.DictReader(f)}
    tau=read(OUT/'thresholds02/thresholds.json');count=0
    with (OUT/'evaluation03/paired_images.csv').open() as f:
        for r in csv.DictReader(f):
            k=tuple(r[n] for n in ('class_name','seed','condition','image'));t=tau[r['class_name']+'_'+r['seed']];score=ss[k]['scores'];y=truth[r['image']];assert int(r['label'])==y
            candidate=int(score['E_mean']>t['E_mean']['n203_rank196'])
            arm='E_mean' if r['baseline']=='EA50' else 'AD_P';rank='n203_rank196' if r['baseline']=='AD203' else 'n50_rank49';control=int(score[arm]>t[arm][rank])
            ca=candidate*hit.get(k+('Amulti',),0);co=control*hit.get(k+('Amulti' if r['baseline']=='EA50' else 'AD',),0)
            for n,v in [('candidate',candidate),('control',control),('candidate_joint',ca),('control_joint',co)]:assert int(r[n])==v;count+=1
    rr=list(csv.DictReader((OUT/'evaluation03/metrics.csv').open()))
    prior=list(csv.DictReader((ROOT/'research/outputs/course_p3_decoupled_v1/metrics.csv').open()));identities=0
    for p in prior:
        r=next(r for r in rr if r['variant']=='EA50' and all(r[k]==p[k] for k in ('class_name','seed','condition')))
        for k in ('recall','fpr','FP','FN','image_auroc','image_ap','pixel_ap','aupro_005','joint_tp'):assert abs(float(r[k])-float(p[k]))<1e-12;identities+=1
    receipt=dict(status='PASS',artifact_hash_checks=checks,raw_decision_and_joint_checks=count,old_EA_identity_checks=identities,source_sha256=sha(Path(__file__)),boundary_cases=read(OUT/'scores02/boundary_cases.json'),no_new_gpu=True)
    save(OUT/'review_receipt.json',receipt);print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
