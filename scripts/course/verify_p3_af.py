"""Independent D043 provenance, decision, baseline and subset-distance checks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import csv
import gzip
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import ARMS,SEEDS,CONDITIONS,seed_for
from scripts.course.run_p3_af import OUT,WORK,check,raw_path

def gzread(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def main():
    check();m=read(MANIFEST);r=read(OUT/'score_receipt.json')
    for file,name in [('scores.json.gz','scores_sha256'),('thresholds.json','thresholds_sha256'),('normal_fits.json','fits_sha256')]:
        assert sha(OUT/file)==r[name],file
    records=gzread(OUT/'scores.json.gz');assert len(records)==13320
    expected={(cls,seed,image,c) for cls,spec in m['classes'].items() for seed in SEEDS
              for image,c in ([(x,'clean') for x in spec['calibration']]+[(x,c) for x in spec['test'] for c in CONDITIONS])}
    actual={(v['class_name'],v['seed'],v['image'],v['condition']) for v in records}
    assert expected==actual and len(actual)==len(records)
    tau=read(OUT/'thresholds.json');fits=read(OUT/'normal_fits.json');split=read(OUT/'execution_protocol.json')['normal_groups']
    for cls in m['classes']:
        for seed in SEEDS:
            fitrows=[v for v in records if v['class_name']==cls and v['seed']==seed and v['image'] in split[cls]['normal_fit']]
            cal=[v for v in records if v['class_name']==cls and v['seed']==seed and v['image'] in split[cls]['normal_threshold']]
            assert len(fitrows)==len(cal)==50
            for arm in ARMS:
                assert tau[cls][str(seed)][arm]==sorted(x['scores'][arm] for x in cal)[48]
            for arm in ['AD','E_mean']:
                v=sorted(x['scores'][arm] for x in fitrows)
                # Independent explicit linear quantile interpolation.
                def q(p):
                    k=49*p;i=int(k);return v[i]+(v[min(49,i+1)]-v[i])*(k-i)
                assert abs(fits[cls][str(seed)][arm]['scale']-(q(.75)-q(.25)))<1e-12
    old=gzread(ROOT/'research/outputs/course_p3_crossmodel_v1/scores/primary.json.gz')
    old={(x['configuration'],x['image']):x for x in old}
    parity=0.;pairs=0
    for x in records:
        if x['condition']!='clean':continue
        original=old[f'ad_common448_k4_s{x["seed"]}',x['image']]
        for new,prior in [('AD','AD_B1'),('AC','AC_B1'),('AD_P','AD_P'),('AC_P','AC_P'),('E_mean','E_mean'),('E_max','E_max'),('E_soft','E_soft')]:
            parity=max(parity,abs(x['scores'][new]-original['scores'][prior]));pairs+=1
    assert parity<1e-12,parity
    max_violation=0.;native_checked=0
    for x in records:
        p=raw_path(x['seed'],x['class_name'],x['image'],x['condition'])
        assert sha(p)==x['raw_sha256']
        with np.load(p) as z:
            for name in ['Bmask','Bdilate','E50','E25','Erandom']:
                max_violation=max(max_violation,float(np.max(z['AD']-z[name])))
            max_violation=max(max_violation,float(np.max(z['Bdilate']-z['Bmask'])),float(np.max(z['E50']-z['E25'])))
            native_checked+=1
        if native_checked%1000==0:print('VERIFY_RAW',native_checked,flush=True)
    assert max_violation<2e-5,max_violation
    coreset_prefixes=0
    for cls in m['classes']:
        for seed in SEEDS:
            p=WORK/'banks'/cls/f'{seed}.npz'
            with np.load(p) as z:
                b=z['bank'];selected=z['E50'];quarter=z['E25'];rand=z['Erandom']
                assert len(selected)==len(b)//2 and len(set(selected.tolist()))==len(selected)
                assert np.array_equal(quarter,selected[:len(b)//4]);assert len(set(rand.tolist()))==len(b)//2
                assert np.max(np.abs((b*b).sum(1)-1))<3e-6
                assert selected[0]==seed_for('af-kcenter-v1',len(b),float(b[0,0]))%len(b)
                closest=np.full(len(b),np.inf,dtype=np.float32)
                for i,idx in enumerate(selected[:16]):
                    if i:assert closest[int(idx)]>=closest.max()-2e-5
                    closest=np.minimum(closest,np.maximum(0,1-b@b[int(idx)]));closest[selected[:i+1]]=-1
                coreset_prefixes+=1
    head_records=[]
    for cls,spec in m['classes'].items():
        for seed in SEEDS:
            refs=sorted(spec['references'][str(seed)]['4'])
            for family in ['cutpaste','scar','shuffle']:
                p=WORK/'heads'/cls/f'{seed}_{family}.pt';v=read(p.with_suffix('.json'))
                assert v['train_sources']==refs[:3] and v['validation_sources']==refs[3:]
                assert v['state_sha256']==sha(p) and v['updates']==200 and v['backbone_updates']==0
                assert v['parameters']==24705
                assert v['selected_step'] in range(20,201,20)
                head_records.append(v)
    select=list(csv.DictReader((OUT/'selective.csv').open()));assert len(select)==6*3*4*2*4
    groups={}
    for v in select:
        total=int(v['normals'])+int(v['anomalies'])
        assert int(v['uncertain'])+int(v['accepted'])==total
        assert int(v['FN_OK'])+int(v['FP_NG'])==int(v['errors'])
        if float(v['delta'])==0:assert int(v['uncertain'])==0
        groups.setdefault((v['class_name'],v['seed'],v['condition'],v['arm']),[]).append(v)
    for group in groups.values():
        rows=sorted(group,key=lambda x:float(x['delta']))
        assert all(int(a['accepted'])>=int(b['accepted']) for a,b in zip(rows,rows[1:]))
        assert all(int(a['FN_OK'])>=int(b['FN_OK']) and int(a['FP_NG'])>=int(b['FP_NG']) for a,b in zip(rows,rows[1:]))
    # Final original-input proof, including current-only feature identities.
    inventory=gzread(OUT/'input_inventory.json.gz')
    for name,digest in inventory.items():assert sha(ROOT/name)==digest,name
    assert read(OUT/'asset_audit.json')['status']=='PASS'
    extra=gzread(OUT/'additional_asset_inventory.json.gz')
    for name,digest in extra.items():assert sha(ROOT/name)==digest,name
    source_proof={}
    for p in (WORK/'features').glob('*.json'):
        v=read(p);assert sha(p.with_suffix('.npz'))==v['sha256']
        source_proof[str(p.with_suffix('.npz').relative_to(ROOT))]=v['sha256']
    with gzip.open(OUT/'new_feature_inventory.json.gz','wt') as f:json.dump(source_proof,f)
    save(OUT/'independent_verification.json',dict(status='PASS',verifier_sha256=sha(Path(__file__)),
        baseline_score_pairs=pairs,baseline_max_abs=parity,raw_predictions=native_checked,
        subset_distance_max_violation=max_violation,coreset_prefixes_16steps=coreset_prefixes,heads=len(head_records),
        selective_rows=len(select),old_input_files_rehashed=len(inventory),additional_asset_files=len(extra),new_feature_files=len(source_proof),
        limitations='coreset first16 greedy choices independently checked; all indices/monotonic subsets verified; current feature identity not historic provenance',
        completed_unix=time.time()))
    print('VERIFIED',pairs,native_checked,len(select),flush=True)

if __name__=='__main__':main()
