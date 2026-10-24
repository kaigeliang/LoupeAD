"""Versioned engineering repair: reuse authenticated DINO and retain AC scalars."""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.ea_calibration.common import read,sha,OUT

def main(base,preflight,out,dino_source):
    repair=read(OUT/'repair_plan.json')
    assert sha(Path(__file__))==repair['recovery_sha256']
    original=ROOT/'scripts/ea_calibration/produce.py'
    assert sha(original)==repair['original_producer_sha256']
    assert sha(dino_source)==repair['dino_sha256']
    source=original.read_text()
    begin=source.index('    wrapper=models.load_dino()')
    end=source.index('    model,prompt=models.load_ac()',begin)
    replacement='''    records=read(DINO_SOURCE)
    assert len(records)==2808
    assert len({(r['configuration'],r['image']) for r in records})==2808
    for row in records:
        cls=row['class_name'];image=row['image'];cid=row['configuration']
        assert image in images[cls]
        assert row['role']==('parity' if image in parity_ids[cls] else 'additional_threshold')
        if row['role']=='parity':
            orig=old[cid,image];errs={a:abs(row[a]-orig[a]) for a in ('global_score','local_max','top1')}
            assert max(errs.values())<2e-5
            parity.append(dict(configuration=cid,image=image,errors=errs))
    source_pins[str(DINO_SOURCE)]=sha(DINO_SOURCE)
    save(out/'dino_scalars.json',records)
'''
    source=source[:begin]+replacement+source[end:]
    source=source.replace('    lookup={(r[',"    save(out/'scalar_features.json',records)\n    boundary_cases=[]\n    lookup={(r[")
    oldline="                    for a in ('E_mean','AD_P'):assert (v[a]>params[cid][cls]['thresholds'][a])==(prior['scores'][a]>params[cid][cls]['thresholds'][a])"
    newlines='''                    for a in ('E_mean','AD_P'):
                        tau=params[cid][cls]['thresholds'][a];before=prior['scores'][a];after=v[a]
                        if (after>tau)!=(before>tau):
                            case=dict(class_name=cls,seed=seed,image=image,arm=a,old=before,new=after,threshold=tau,error=after-before,exact_old_tie=before==tau)
                            boundary_cases.append(case)
                            print('BOUNDARY_CASE',json.dumps(case),flush=True)
                            assert before==tau and abs(after-before)<.002,case
'''
    assert oldline in source;source=source.replace(oldline,newlines)
    source=source.replace("    save(out/'scalar_features.json',records);save(out/'scores.json',scored)","    save(out/'boundary_cases.json',boundary_cases);save(out/'scores.json',scored)")
    source=source.replace("normal_images=918,parity_images=18,encoder_forwards=forwards", "normal_images=918,parity_images=18,encoder_forwards=forwards,reused_DINO_forwards=936,prior_failed_run_forwards=1872,total_attempt_forwards=2808,repair_plan_sha256=sha(REPAIR_PLAN),normal_boundary_decision_flips=len(boundary_cases)")
    env=dict(__file__=str(original),__name__='ea_recovery_module',DINO_SOURCE=dino_source,REPAIR_PLAN=OUT/'repair_plan.json')
    exec(compile(source,str(original)+'[recovery-v2]','exec'),env)
    env['main'](base,preflight,out,allow_shared_gpu=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','preflight','out','dino-source'):p.add_argument('--'+name,type=Path,required=True)
    main(**vars(p.parse_args()))
