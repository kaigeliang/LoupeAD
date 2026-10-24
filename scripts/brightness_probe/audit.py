"""Rebuild score transforms and OOF regressions from sealed raw normal scalars."""
import sys,csv,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
B=ROOT/'research/outputs/course_p3_brightness_probe_v1'
def main():
    plan=read(B/'plan.json');sc=B/'scores01';an=B/'analysis01';checks=0
    for root in (sc,an):
        rr=read(root/'receipt.json')
        assert rr['plan_sha256']==sha(B/'plan.json')
        for name,h in rr['artifacts'].items():assert sha(root/name)==h;checks+=1
    raw={(r['configuration'],r['image']):r for r in read(sc/'scalar_features.json')}
    params=read(CM/'parameters/primary.json');old={(r['configuration'],r['image']):r for r in gz(CM/'scores/primary.json.gz')}
    ss=read(sc/'scores.json');idx={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in ss}
    transform_checks=0
    for r in ss:
        cid=f"ad_common448_k4_s{r['seed']}";token=r['image']+'|'+r['condition'];v=transform(raw['ac_common448',token],raw[cid,token],params[cid][r['class_name']])
        for arm,x in v.items():assert abs(x-r['scores'][arm])<1e-12;transform_checks+=1
    details=list(csv.DictReader((an/'paired_responses.csv').open()));models=list(csv.DictReader((an/'fold_models.csv').open()));summary=list(csv.DictReader((an/'normal_cv.csv').open()));count=0
    for r in details:
        seed=int(r['seed']);k=r['class_name'],seed,r['image'],r['condition'];s=idx[k];prior=old[f'ad_common448_k4_s{seed}',r['image']]['scores']['E_mean']
        assert abs(float(r['delta_score'])-(s['scores']['E_mean']-prior))<1e-12
        assert abs(float(r['delta_luminance'])-(s['changed_luminance']-s['clean_luminance']))<1e-12
        ids=sorted(plan['normal_ids'][r['class_name']],key=lambda i:hashlib.sha256(('brightness-probe-v1|'+i).encode()).hexdigest());assert ids.index(r['image'])%5==int(r['fold']);count+=3
    for m in models:
        train=[r for r in details if r['class_name']==m['class_name'] and r['seed']==m['seed'] and r['fold']!=m['fold']];held=[r for r in details if r['class_name']==m['class_name'] and r['seed']==m['seed'] and r['fold']==m['fold']]
        assert not {r['image'] for r in train}&{r['image'] for r in held};assert len(train)==80 and len(held)==20
        beta=math.fsum(float(r['delta_score'])*float(r['delta_luminance']) for r in train)/math.fsum(float(r['delta_luminance'])**2 for r in train)
        assert abs(beta-float(m['beta']))<1e-10
        for r in held:
            assert abs(beta*float(r['delta_luminance'])-float(r['predicted_delta']))<1e-10
            assert abs(float(r['delta_score'])-float(r['predicted_delta'])-float(r['residual']))<1e-10;count+=2
    for s in summary:
        rr=[r for r in details if all(r[k]==s[k] for k in ('class_name','seed','condition'))];before=math.fsum(abs(float(r['delta_score'])) for r in rr)/50;after=math.fsum(abs(float(r['residual'])) for r in rr)/50
        assert abs(before-float(s['uncorrected_MAE']))<1e-12 and abs(after-float(s['OOF_residual_MAE']))<1e-12;count+=2
    r=read(sc/'receipt.json');assert r['encoder_forwards']=={'DINO':600,'AC':600};assert read(B/'execution01/exit.json')['exit_code']==0
    save(B/'audit.json',dict(status='PASS',file_hash_checks=checks,raw_transform_checks=transform_checks,OOF_checks=count,encoder_forwards=1200,source_sha256=sha(Path(__file__)),input_score_receipt_sha256=sha(sc/'receipt.json'),input_analysis_receipt_sha256=sha(an/'receipt.json'),limitation='Arithmetic replay; not independent model inference or test effectiveness validation'))
    print('PASS',transform_checks,count)
if __name__=='__main__':main()
