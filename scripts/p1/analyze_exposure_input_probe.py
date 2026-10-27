"""Predeclared normal-only pixel probe decision; no detection metrics."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,save_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    run=args.run.resolve(); protocol_path=ROOT/'research/outputs/exposure_input_probe_v1/protocol.json'
    protocol=json.loads(protocol_path.read_text()); receipt=json.loads((run/'receipt.json').read_text())
    if sha256(__file__)!=protocol['analyzer_sha256'] or receipt['protocol_sha256']!=sha256(protocol_path) or receipt['rows_sha256']!=sha256(run/'rows.json') or receipt['rows']!=512: raise ValueError('RECEIPT_OR_HASH_MISMATCH')
    rows=json.loads((run/'rows.json').read_text()); result={}; good=True; wins=0
    for cls in protocol['classes']:
        summary={}
        for cond in ('dim','bright'):
            group=[r for r in rows if r['class']==cls and r.get('condition')==cond]
            if len(group)!=32: raise ValueError('CONDITION_COUNT_MISMATCH')
            raw=np.mean([r['raw_drift'] for r in group]); med=np.mean([r['median_drift'] for r in group]); mean=np.mean([r['mean_drift'] for r in group])
            if raw<=0 or mean<=0: raise ValueError('DEGENERATE_DRIFT')
            summary[cond]={'raw_mean':float(raw),'median_mean':float(med),'mean_mean':float(mean),
                           'median_vs_raw':float(med/raw),'median_vs_mean':float(med/mean),
                           'mean_saturation_fraction':float(np.mean([r['saturated_channel_fraction'] for r in group]))}
            good &= med/raw <= .5 and med/mean <= 1.05
        if all(summary[cond]['median_vs_mean']<=.95 for cond in ('dim','bright')): wins+=1
        for sign in (-1,1):
            group=[r for r in rows if r['class']==cls and r.get('polarity')==sign]
            if len(group)!=32: raise ValueError('EDIT_COUNT_MISMATCH')
            valid=[r for r in group if r['raw_local_delta']>=1/255]
            ratio=float(np.mean([r['median_local_delta']/r['raw_local_delta'] for r in valid])) if valid else None
            summary['edit_'+str(sign)]={'valid_count':len(valid),'invalid_count':32-len(valid),'mean_retention_ratio':ratio}
            good &= len(valid)>=29 and ratio is not None and ratio>=.8
        result[cls]=summary
    good &= wins>=3
    result={'status':'INPUT_PROBE_QUALIFIES_FOR_MODEL_SCREEN' if good else 'INPUT_PROBE_CRITERIA_NOT_MET',
            'class_results':result,'classes_beating_mean_both_directions':wins,
            'scope':'Normal-only pixel-domain probe on exposed development calibration normals. Synthetic edits are not real defects, pixel invariance does not show encoder or detection invariance, and the same inputs are not independent confirmation.'}
    save_json(run/'analysis/summary.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__': main()
