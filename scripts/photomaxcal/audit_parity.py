"""CPU-only audit of PhotoMaxCal clean-score parity; never evaluates test outcomes."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
SEEDS=(17,29,43)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse_bank_check(p):
    raw=Path(p).read_text()
    if raw.endswith('\\n'):raw=raw[:-2]
    return json.loads(raw)
def transform_detail(row,expert_params):
    from research.course.p3_readout import scores
    from research.course.p3_crossmodel import align
    base,_,_=scores(row['global_score'],row['local_max'],row['top1'],expert_params['fit'])
    return {'raw_P':float(base['P']),'aligned_P':float(align(base['P'],expert_params['alignment']))}
def main(raw_dir,clean_scores,params_path,preflight_path,out_dir):
    raw_dir,clean_scores,params_path,preflight_path,out_dir=map(Path,(raw_dir,clean_scores,params_path,preflight_path,out_dir))
    protocol=read(raw_dir/'protocol.json');preflight=read(preflight_path)
    assert sha(raw_dir/'produce_used.py')==protocol['source_code_sha256']['produce.py']
    assert sha(clean_scores)==preflight['normal_threshold_clean_scores_sha256']
    assert int((raw_dir/'exit_retry01').read_text().strip())==1
    dino=read(raw_dir/'dino_scalars.json');acraw=read(raw_dir/'ac_scalars.json')
    assert len(dino)==1854 and len(acraw)==618
    bank=read(raw_dir/'banks_complete.json');check=parse_bank_check(raw_dir/'bank_hash_verification.json')
    assert bank['status']=='COMPLETE' and 0<bank['bank_forward_count']<=576
    assert check['status']=='PASS_BANK_HASH_RECHECK' and check['bank_count']==18
    assert {x['key']:x['sha256'] for x in check['banks']}==bank['bank_sha256']
    normal=read(clean_scores);old_by_id={(r['class_name'],int(r['seed']),r['image']):r for r in normal}
    assert len(old_by_id)==900
    old_rows=json.load(gzip.open(ROOT/'research/outputs/course_p3_af_v1/scores.json.gz','rt'))
    old={(r['class_name'],r['seed'],r['image']):r for r in old_rows
         if r['role']=='calibration' and r['condition']=='clean' and
         (r['class_name'],r['seed'],r['image']) in old_by_id}
    assert len(old)==900
    params=read(params_path)
    ac={(r['class_name'],r['image'],r['condition']):r for r in acraw}
    ad={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in dino}
    parity={c:sorted({i for cc,s,i in old_by_id if cc==c},key=lambda i:hashlib.sha256(('photomaxcal-parity-v1|'+i).encode()).hexdigest())[:3] for c in CLASSES}
    rows=[]
    for cls in CLASSES:
        for image in parity[cls]:
            for seed in SEEDS:
                cfg=params[f'ad_common448_k4_s{seed}'][cls]
                oldrow=old[cls,seed,image]
                new_ad=ad[cls,seed,image,'clean'];new_ac=ac[cls,image,'clean']
                ap=transform_detail(new_ad,cfg['experts']['AD']);cp=transform_detail(new_ac,cfg['experts']['AC'])
                new_e=(ap['aligned_P']+cp['aligned_P'])/2
                rows.append(dict(class_name=cls,seed=seed,image=image,
                    old_E_mean=float(oldrow['scores']['E_mean']),new_E_mean=float(new_e),
                    absolute_E_mean_error=abs(new_e-float(oldrow['scores']['E_mean'])),
                    old_AD_P=float(oldrow['scores']['AD_P']),new_AD_P=ap['raw_P'],
                    abs_AD_P_error=abs(ap['raw_P']-float(oldrow['scores']['AD_P'])),
                    old_AC_P=float(oldrow['scores']['AC_P']),new_AC_P=cp['raw_P'],
                    abs_AC_P_error=abs(cp['raw_P']-float(oldrow['scores']['AC_P'])),
                    old_AC_global=float(oldrow['scores']['AC']),new_AC_global=float(new_ac['global_score']),
                    abs_AC_global_error=abs(float(new_ac['global_score'])-float(oldrow['scores']['AC'])),
                    old_AC_map_max=float(oldrow['ac_map_max']),new_AC_map_max=float(new_ac['local_max']),
                    abs_AC_map_max_error=abs(float(new_ac['local_max'])-float(oldrow['ac_map_max'])),
                    abs_AD_global_error=abs(float(new_ad['global_score'])-float(oldrow['scores']['AD'])),
                    abs_AD_map_max_error=abs(float(new_ad['local_max'])-float(oldrow['ad_map_max']))))
    assert len(rows)==54
    err=max(r['absolute_E_mean_error'] for r in rows)
    maxima={k:max(r[k] for r in rows) for k in ('absolute_E_mean_error','abs_AD_P_error','abs_AC_P_error',
        'abs_AC_global_error','abs_AC_map_max_error','abs_AD_global_error','abs_AD_map_max_error')}
    out_dir.mkdir(parents=True,exist_ok=True)
    bank_norm=out_dir/'bank_hash_verification_parsed.json'
    with bank_norm.open('x') as f:json.dump(check,f,indent=2);f.write('\n')
    diag=out_dir/'parity_diagnostic.json'
    with diag.open('x') as f:json.dump({'status':'FAIL_PARITY_GATE','gate':1e-6,'max_abs_E_mean_error':err,
        'checks':rows,'component_error_maxima':maxima,'scope':'54 clean normal checks (18 image IDs x 3 seeds); no test scores or GT'},f,indent=2);f.write('\n')
    artifacts={name:sha(raw_dir/name) for name in ('dino_scalars.json','ac_scalars.json','banks_complete.json',
        'bank_hash_verification.json','resource_start.json','produce_used.py','produce_retry01.log','exit_retry01','protocol.json')}
    artifacts['clean_normal_scores_sha256']=sha(clean_scores);artifacts['preflight_sha256']=sha(preflight_path)
    artifacts['bank_hash_verification_parsed.json']=sha(bank_norm);artifacts['parity_diagnostic.json']=sha(diag)
    result={'status':'STOPPED_PARITY_FAIL','candidate_effect':'NOT_EVALUATED','clean_parity_gate':1e-6,
        'max_abs_E_mean_error':err,'checks':54,'parity_images':18,'seeds':list(SEEDS),
        'forwards':{'DINO_query':618,'DINO_common448_bank':bank['bank_forward_count'],'AC':618},
        'bank_hash_recheck':'PASS_18_OF_18','test_scores_read_for_candidate':False,'GT_decoded':False,
        'method':'No thresholds were recomputed and no candidate test metrics were produced.',
        'limitations':['Threshold-only candidate was not evaluated because clean score parity failed.','No independent confirmation or small-component joint-protection claim.'],
        'component_error_maxima':maxima,'artifacts':artifacts}
    with (out_dir/'result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ('raw-dir','clean-scores','params-path','preflight-path','out-dir'):a.add_argument('--'+n,type=Path,required=True)
    main(**{k.replace('-','_'):v for k,v in vars(a.parse_args()).items()})
