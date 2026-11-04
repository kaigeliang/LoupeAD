"""Post-seal geometry sensitivity; never alters the frozen primary verdict."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    root=Path(args.run);sys.path.insert(0,str(root/'source'))
    from run import sha,ARMS,CONDITIONS,write
    from evaluate import transformed_gt,counts
    seal=json.loads((root/'prediction_seal.json').read_text())
    assert seal['status']=='SEALED_PRE_GT'
    assert json.loads((root/'evaluation/summary.json').read_text())['status']=='COMPLETE'
    assert sha(root/'predictions.json')==seal['files']['predictions.json']
    manifest=json.loads((root/'manifest.json').read_text())
    data=Path(json.loads((root/'contract.json').read_text())['data'])
    samples={r['id']:r for r in manifest['samples'] if r['role']=='query'}
    rows=json.loads((root/'predictions.json').read_text())
    valid={c:np.ones((256,256),dtype=np.uint8) for c in CONDITIONS}
    for c in ['rot_p12','rot_m12','combined']:
        angle=-12 if c=='rot_m12' else 12
        mat=cv2.getRotationMatrix2D((127.5,127.5),angle,1)
        valid[c]=cv2.warpAffine(valid[c],mat,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    geometry={};empty=[]
    for sid,sample in samples.items():
        if not sample['label']:continue
        assert sha(data/sample['mask'])==sample['mask_sha256']
        for c in CONDITIONS:
            gt,check=transformed_gt(data,sample,c);assert np.array_equal(check,valid[c].astype(bool))
            n=int(gt.sum());geometry[sid,c]=n
            if not n:empty.append({'id':sid,'condition':c,'label':1,'geometry':'EMPTY_AFTER_TRANSFORM'})
    peak_counts=defaultdict(lambda:{'normal_FP':0,'normal_FP_peak_invalid':0,'normal_FP_peak_valid':0})
    invalid_cases=[]
    for r in rows:
        if r['label'] or not r['alert']:continue
        rel=r['map_file'];assert sha(root/rel)==seal['files'][rel]
        m=np.load(root/rel)['maps'].mean(0);y,x=np.unravel_index(m.argmax(),m.shape)
        peak_valid=bool(valid[r['condition']][y,x])
        key=r['arm']+'/'+r['class_name']+'/'+r['condition'];peak_counts[key]['normal_FP']+=1
        peak_counts[key]['normal_FP_peak_valid' if peak_valid else 'normal_FP_peak_invalid']+=1
        if not peak_valid:invalid_cases.append({k:r[k] for k in ['arm','class_name','id','condition','score','threshold']})
    visible_metrics={}
    for arm in ARMS:
        visible_metrics[arm]={}
        for c in CONDITIONS+['perturbed']:
            rr=[r for r in rows if r['arm']==arm and
                (r['condition']!='clean' if c=='perturbed' else r['condition']==c) and
                (r['label']==0 or geometry[r['id'],r['condition']]>0)]
            visible_metrics[arm][c]=counts(rr)
    result={'status':'COMPLETE_A_POSTHOC_SELF_CHECK','primary_verdict_changed':False,
            'scope':'Geometry-only sensitivity, not human visibility or causal attribution. No new model calls.',
            'GT_grid':'positive area union to256 then nearest affine, exactly frozen evaluation convention',
            'empty_GT_source_conditions':empty,'empty_GT_count':len(empty),
            'normal_FP_peak_counts':dict(peak_counts),'normal_FP_invalid_peak_cases':invalid_cases,
            'visible_GT_only_sensitivity':visible_metrics,
            'warning':'Invalid peak indicates synthetic rotation fill, not proof that all score change is caused by fill. A receptive field may cross the boundary even with a valid peak.'}
    write(root/'evaluation/visibility_diagnostic.json',result)
    print(json.dumps({'empty_GT_count':len(empty),'normal_FP_invalid_peak_observations':len(invalid_cases)}))


if __name__=='__main__':main()
