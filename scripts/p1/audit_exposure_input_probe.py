"""Independent scalar and gate audit of saved fixed exposure probe."""
import argparse,json,statistics
from pathlib import Path
from common import save_json,sha256

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
rows=json.loads((run/'rows.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text())
if len(rows)!=512: raise ValueError('COUNT_MISMATCH')
errs=[]; wins=0;good=True
for cls,v in summary['class_results'].items():
    for cond in ('dim','bright'):
        g=[r for r in rows if r['class']==cls and r.get('condition')==cond]
        if len(g)!=32: raise ValueError('COUNT_MISMATCH')
        a=statistics.mean(r['raw_drift'] for r in g);b=statistics.mean(r['median_drift'] for r in g);c=statistics.mean(r['mean_drift'] for r in g)
        metrics={'raw_mean':a,'median_mean':b,'mean_mean':c,'median_vs_raw':b/a,'median_vs_mean':b/c,
                 'mean_saturation_fraction':statistics.mean(r['saturated_channel_fraction'] for r in g)}
        errs += [abs(value-v[cond][key]) for key,value in metrics.items()]
        good &= b/a<=.5 and b/c<=1.05
    wins+=int(all(v[cond]['median_vs_mean']<=.95 for cond in ('dim','bright')))
    for sign in (-1,1):
        group=[r for r in rows if r['class']==cls and r.get('polarity')==sign]
        selected=[r for r in group if r['raw_local_delta']>=1/255]
        record=v['edit_'+str(sign)]
        if len(group)!=32 or len(selected)!=record['valid_count'] or 32-len(selected)!=record['invalid_count']: raise ValueError('EDIT_COUNT_MISMATCH')
        if selected:
            ratio=statistics.mean(r['median_local_delta']/r['raw_local_delta'] for r in selected)
            errs.append(abs(ratio-record['mean_retention_ratio']))
        else: ratio=None
        good &= len(selected)>=29 and ratio is not None and ratio>=.8
good &= wins>=3
if wins!=summary['classes_beating_mean_both_directions'] or summary['status']!=('INPUT_PROBE_QUALIFIES_FOR_MODEL_SCREEN' if good else 'INPUT_PROBE_CRITERIA_NOT_MET') or max(errs)>1e-12: raise ValueError('RESULT_MISMATCH')
result={'status':'PASS','rows':len(rows),'classes':len(summary['class_results']),'max_abs_error':max(errs),'audit_sha256':sha256(__file__),
        'scope':'Arithmetic and gate audit over saved scalars; no independent image decoding, normalization reconstruction or sensor invariance claim.'}
save_json(run/'analysis/independent_audit.json',result);print(json.dumps(result,indent=2))
