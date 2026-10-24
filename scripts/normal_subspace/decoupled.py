"""Frozen E-mean image decisions + Amulti localization, replayed from sealed rows."""
import csv,gzip,json,hashlib
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[2];AF=ROOT/'research/outputs/course_p3_af_v1';OUT=ROOT/'research/outputs/course_p3_decoupled_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def table(p,rr):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def main():
    plan=read(OUT/'plan.json')
    for n,h in plan['input_sha256'].items():assert sha(ROOT/n)==h,n
    assert sha(Path(__file__))==plan['source_sha256'];assert not (OUT/'receipt.json').exists()
    with (AF/'per_class.csv').open() as f:metrics=list(csv.DictReader(f))
    with gzip.open(AF/'components.csv.gz','rt') as f:components=list(csv.DictReader(f))
    with gzip.open(AF/'scores.json.gz','rt') as f:scores=json.load(f)
    thresholds=read(AF/'thresholds.json');lookup={(r['class_name'],str(r['seed']),r['condition'],r['image']):r for r in scores}
    rows=[];jointrows=[];classchecks=[]
    for im in [r for r in metrics if r['arm']=='E_mean']:
        cls,seed,cond=im['class_name'],im['seed'],im['condition'];mp=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['arm'])==(cls,seed,cond,'Amulti'));base=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['arm'])==(cls,seed,cond,'AD_P'))
        comp=[r for r in components if (r['class_name'],r['seed'],r['condition'],r['arm'])==(cls,seed,cond,'Amulti')];joint=joint_hit=0
        for r in comp:
            sc=lookup[cls,seed,cond,r['image']]['scores']['E_mean'];pred=sc>thresholds[cls][seed]['E_mean'];anyhit=int(r['gt_any_hit']);joint+=int(pred)*anyhit;joint_hit+=int(pred)*int(r['hits']);jointrows.append(dict(class_name=cls,seed=int(seed),condition=cond,image=r['image'],image_NG=pred,gt_any_hit=anyhit,regions=int(r['regions']),hits=int(r['hits']),joint_TP=int(pred)*anyhit))
        r={k:im[k] for k in ['class_name','seed','condition']};r.update(arm='EA_split');r.update({k:float(im[k]) for k in ['image_auroc','image_ap','fpr','recall']});r.update({k:int(im[k]) for k in ['FP','FN','TP','TN']});r.update({k:float(mp[k]) for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030','small_region_hit_rate','region_hit_rate']});r['joint_tp']=joint;r['joint_components']=joint_hit;rows.append(r)
        classchecks.append(dict(class_name=cls,seed=int(seed),condition=cond,recall_delta=float(im['recall'])-float(base['recall']),fpr_delta=float(im['fpr'])-float(base['fpr']),FP_delta=int(im['FP'])-int(base['FP']),FN_delta=int(im['FN'])-int(base['FN']),joint_tp_delta=joint-int(float(base['joint_tp']))))
        # Exact reconstruction of pre-existing Amulti joint endpoint is an identity control.
        oldjoint=sum(int(lookup[cls,seed,cond,x['image']]['scores']['Amulti']>thresholds[cls][seed]['Amulti'])*int(x['gt_any_hit']) for x in comp)
        assert oldjoint==int(float(mp['joint_tp'])),(cls,seed,cond,oldjoint,mp['joint_tp'])
    keys=['image_auroc','image_ap','recall','fpr','pixel_ap','aupro_005'];macro=[];gates=[]
    for cond in ['clean','dim_070','bright_130','shift_12_m8']:
        for a in ['EA_split','AD_P','Amulti','E_mean']:
            rr=[r for r in (rows if a=='EA_split' else metrics) if r['condition']==cond and r['arm']==a];assert len(rr)==18
            macro.append(dict(condition=cond,arm=a,**{k:mean(float(r[k]) for r in rr) for k in keys},**{k:sum(int(float(r[k])) for r in rr) for k in ['FP','FN','joint_tp']}))
        cand=next(r for r in macro if r['condition']==cond and r['arm']=='EA_split');base=next(r for r in macro if r['condition']==cond and r['arm']=='AD_P')
        checks={k:(cand[k]<=base[k] if k in ['FP','fpr','FN'] else cand[k]>=base[k]) for k in keys+['FP','FN','joint_tp']};gates.append(dict(condition=cond,checks=checks,PASS=all(checks.values())))
    table(OUT/'metrics.csv',rows);table(OUT/'macro.csv',macro);table(OUT/'joint_images.csv',jointrows);table(OUT/'class_protection.csv',classchecks)
    save(OUT/'receipt.json',dict(status='MACRO_SYSTEM_CANDIDATE' if all(r['PASS'] for r in gates) else 'TRADEOFF_ONLY',gates=gates,class_recall_regression_cells=sum(r['recall_delta']<0 for r in classchecks),class_FPR_over_2pp_cells=sum(r['fpr_delta']>.02+1e-12 for r in classchecks),source_sha256=sha(Path(__file__)),plan_sha256=sha(OUT/'plan.json'),score_updates=0,threshold_updates=0,encoder_forwards=0,gpu_used=False,existing_joint_identity_checks=72,limits=['Engineering composition of two known strong controls, not a new scoring mechanism','Old-six exposed development; no independent confirmation','Original D040 failures and twelve-class worst-cell protection remain; macro candidate does not override them','Independent pixel maps unchanged fromAmulti; no new end-to-end PixelAP/AUPRO claim','Cost includes AC plusDINO448/672; deployment latency not newly measured'],artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['plan.json','README.md','receipt.json']}))
    print(json.dumps(read(OUT/'receipt.json'),indent=2));print(json.dumps(macro,indent=2))
if __name__=='__main__':main()
