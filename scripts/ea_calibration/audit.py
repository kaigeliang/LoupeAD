"""Independent threshold ranks and confusion/joint-count audit of completed run."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main(scores,sealed,evaluation,out):
    check();assert not out.exists();out.mkdir(parents=True)
    hashes=0
    for folder in (scores,sealed,evaluation):
        receipt=read(folder/'receipt.json')
        for n,h in receipt['artifacts'].items():assert sha(folder/n)==h,(folder,n);hashes+=1
    old=gz(CM/'scores/primary.json.gz');oldidx={(r['configuration'],r['image']):r for r in old};newidx={(r['class_name'],r['seed'],r['image']):r for r in read(scores/'scores.json')};scalars={(r['configuration'],r['image']):r for r in read(scores/'scalar_features.json')};params=read(CM/'parameters/primary.json');budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json');taus=read(sealed/'thresholds.json');ranks=0;transforms=0
    for cid,groups in params.items():
        seed=int(cid.split('_s')[-1])
        for cls,p in groups.items():
            ids=budget['classes'][cls]['additional_threshold_ids']
            for image in ids:
                bases={};aligned={}
                for name,cc in [('AC','ac_common448'),('AD',cid)]:
                    row=scalars[cc,image];fit=p['experts'][name]['fit'];zg=(row['global_score']-fit['global']['median'])/fit['global']['scale'];zl=(row['local_max']-fit['local']['median'])/fit['local']['scale'];v=max(zg,zl);a=p['experts'][name]['alignment'];aligned[name]=(v-a['median'])/a['scale'];bases.update({name+'_B1':row['global_score'],name+'_B2':row['local_max'],name+'_B3':row['top1'],name+'_B4':(zg+zl)/2,name+'_P':v})
                bases.update(E_mean=(aligned['AC']+aligned['AD'])/2,E_max=max(aligned.values()),E_soft=float(np.logaddexp(aligned['AC'],aligned['AD'])-np.log(2)))
                for arm,v in bases.items():assert abs(v-newidx[cls,seed,image]['scores'][arm])<1e-12;transforms+=1
            for arm,tt in taus[f'{cls}_{seed}'].items():
                values=[oldidx[cid,i]['scores'][arm] for i in p['normal_threshold']];values+= [newidx[cls,seed,i]['scores'][arm] for i in ids]
                assert len(values)==203
                for field,index in [('n203_rank196',195),('n203_rank194_secondary',193)]:assert sorted(values)[index]==tt[field];ranks+=1
                assert sorted(values[:50])[48]==tt['n50_rank49'];ranks+=1
    with (evaluation/'paired_images.csv').open() as f:pairs=list(csv.DictReader(f))
    with (evaluation/'metrics.csv').open() as f:metrics=list(csv.DictReader(f))
    counts=0
    for row in metrics:
        name=row['variant']
        if name not in ('EA203','EA50','AD50','AD203'):continue
        rr=[r for r in pairs if (r['class_name'],r['seed'],r['condition'])==(row['class_name'],row['seed'],row['condition']) and r['baseline']==('EA50' if name=='EA203' else name)]
        prefix='candidate' if name=='EA203' else 'control';normal=[r for r in rr if r['label']=='0'];anomaly=[r for r in rr if r['label']=='1'];fp=sum(int(r[prefix]) for r in normal);fn=sum(1-int(r[prefix]) for r in anomaly)
        calculated=dict(FP=fp,FN=fn,fpr=fp/len(normal),recall=1-fn/len(anomaly),joint_tp=sum(int(r[prefix+'_joint']) for r in rr))
        for k,v in calculated.items():assert abs(float(row[k])-v)<1e-12,(name,k);counts+=1
    save(out/'receipt.json',dict(status='PASS',file_hashes=hashes,independent_transformed_scores=transforms,independent_rank_checks=ranks,paired_count_checks=counts,plan_sha256=sha(OUT/'plan.json'),evaluation_receipt_sha256=sha(evaluation/'receipt.json'),scope='Recomputes13-arm transforms, integer ranks and image/joint counts; no second encoder implementation or fresh pixel evaluation'))
    print(json.dumps(read(out/'receipt.json'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('scores','sealed','evaluation','out'):p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
