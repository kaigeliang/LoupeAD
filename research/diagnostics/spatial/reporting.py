"""Batch role routing and reviewable JSON/CSV export over existing score caches."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from .baselines import ARMS,fit_normal_scale
from .evaluation import require_partition,fit_thresholds,evaluate_group


def evaluate_records(records,annotations,*,partition=None,alpha=.10):
    """No feature extraction. Non-synthetic records require frozen ID binding."""
    records=list(records)
    if not records:raise ValueError('No cached records')
    synthetic=all(r.metadata.get('data_origin')=='SYNTHETIC_ARRAYS_ONLY' for r in records)
    if not synthetic and partition is None:
        raise ValueError('Frozen role partition required for non-synthetic cache')
    if partition is not None:require_partition(records,partition)
    keys=[(r.model,r.sample_id) for r in records]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate model/sample cache identity')
    query_ids={r.sample_id for r in records if r.role=='development_query'}
    if set(annotations)!=query_ids:raise ValueError('Exact development GT inventory required')
    groups=defaultdict(list)
    for r in records:groups[r.model,r.class_name].append(r)
    reports=[]
    for (model,cls),rs in sorted(groups.items()):
        by_role={role:[r for r in rs if r.role==role] for role in
                 ['calibration_fit','calibration_threshold','development_query']}
        if not all(by_role.values()):raise ValueError('Missing fit/threshold/development records')
        scale=fit_normal_scale(by_role['calibration_fit'])
        thresholds=fit_thresholds(by_role['calibration_threshold'],scale,alpha)
        qs=by_role['development_query']
        reports.append(evaluate_group(qs,{q.sample_id:annotations[q.sample_id] for q in qs},scale,thresholds))
    macro={}
    for model in sorted({r.model for r in records}):
        ms=[g for g in reports if g['model']==model]
        def average(values):
            xs=[v for v in values if v is not None]
            return dict(mean=float(np.mean(xs)) if xs else None,covered_classes=len(xs),total_classes=len(ms))
        macro[model]={arm:{'pixel_ap':average([g['arms'][arm]['covered_diagnostic']['ap'] for g in ms]),
                           'aupro':average([g['arms'][arm]['covered_diagnostic']['aupro']['value'] for g in ms])}
                      for arm in ARMS}
    return dict(schema='spatial-diagnostic-report-v1',data_origin='SYNTHETIC_ARRAYS_ONLY_NOT_MODEL_RESULTS' if synthetic else 'CACHED_SCORE_EVALUATION',
                groups=reports,macro_covered_diagnostic=macro,
                note='Macro mean per model across classes, never pooled cross-class native scores. Scientific results remain NOT_RUN for synthetic preparation.')


def export_report(report,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    (directory/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for key in ['components','native_components','paired_components']:
        rows=[]
        for group in report['groups']:
            for row in group[key]:rows.append({**row,'model':group['model'],'class_name':group['class_name']})
        if rows:
            with (directory/f'{key}.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
                writer.writeheader();writer.writerows(rows)
