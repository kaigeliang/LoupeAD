"""Post-hoc normalized grid displacement audit, reusing sealed development traces."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--operating-audit',type=Path,required=True)
    args=p.parse_args(); run=args.run.resolve(); op=json.loads(args.operating_audit.read_text())
    persistent={i for v in op['classes'].values() for i in v['persistent_miss_images']}
    traces=json.loads((run/'analysis/patch_trace_summary.json').read_text())
    images=sorted({(r['class_name'],r['image']) if 'class_name' in r else (r['image'].split('/')[0],r['image']) for r in traces})
    if len(images)!=48 or len(persistent)!=15: raise ValueError('INPUT_COUNT_MISMATCH')
    digest=hashlib.sha256(); per_image=[]; groups=0
    def touch(path):
        digest.update(str(path.relative_to(run)).encode()+b'\0'+sha(path).encode()+b'\n')
    for cls,image in images:
        token=hashlib.sha256(image.encode()).hexdigest()[:16]
        gp=run/f'gt_analysis_{token}.npz'; mp=run/f'query_{token}.json'; touch(gp); touch(mp)
        gt=np.load(gp)['gt_cell_occupancy'].ravel()>0
        h,w=json.loads(mp.read_text())['geometry']['grid_hw']
        if len(gt)!=h*w: raise ValueError('GT_GEOMETRY_MISMATCH')
        yy,xx=np.divmod(np.arange(h*w),w); qy=(yy+.5)/h; qx=(xx+.5)/w
        results=[]
        for seed in (17,29,43):
            folder=run/cls/f'seed{seed}'/'k4'/'A1_no_rotation'; cp=folder/'bank_catalog.json'; tp=folder/f'{token}.npz'
            touch(cp); touch(tp); catalog=json.loads(cp.read_text()); z=np.load(tp)
            block=z['source_block_id'].ravel(); sr=z['source_patch_row'].ravel(); sc=z['source_patch_col'].ravel()
            keep=z['query_keep_mask'].ravel().astype(bool); angles=z['source_angle_degrees'].ravel()
            if len(block)!=len(gt) or np.any(angles!=0) or np.any(block>=len(catalog)): raise ValueError('PROVENANCE_MISMATCH')
            dims=np.array([c['geometry']['grid_hw'] for c in catalog]); refh=dims[block,0]; refw=dims[block,1]
            if np.any(sr<0) or np.any(sr>=refh) or np.any(sc<0) or np.any(sc>=refw): raise ValueError('REFERENCE_GRID_OUT_OF_BOUNDS')
            displacement=np.sqrt((qy-(sr+.5)/refh)**2+(qx-(sc+.5)/refw)**2)
            pos=gt&keep; neg=(~gt)&keep
            if not pos.any() or not neg.any(): raise ValueError('EMPTY_KEPT_GRID_GROUP')
            results.append({'seed':seed,'gt_kept_cells':int(pos.sum()),'non_gt_kept_cells':int(neg.sum()),
                            'gt_median_displacement':float(np.median(displacement[pos])),
                            'non_gt_median_displacement':float(np.median(displacement[neg])),
                            'gt_fraction_above_quarter_diagonal':float(np.mean(displacement[pos]>.25*np.sqrt(2))),
                            'non_gt_fraction_above_quarter_diagonal':float(np.mean(displacement[neg]>.25*np.sqrt(2)))})
            groups+=1
        per_image.append({'class':cls,'image':image,'persistent_fn':image in persistent,'seeds':results,
                          'gt_median_mean_over_seed':float(np.mean([x['gt_median_displacement'] for x in results])),
                          'non_gt_median_mean_over_seed':float(np.mean([x['non_gt_median_displacement'] for x in results]))})
    if groups!=144: raise ValueError('GROUP_COUNT_MISMATCH')
    summaries={}
    for cls in sorted({r['class'] for r in per_image}):
        a=[r for r in per_image if r['class']==cls]
        summaries[cls]={'images':len(a),'mean_gt_median':float(np.mean([r['gt_median_mean_over_seed'] for r in a])),
                        'mean_non_gt_median':float(np.mean([r['non_gt_median_mean_over_seed'] for r in a])),
                        'gt_median_above_non_gt_images':sum(r['gt_median_mean_over_seed']>r['non_gt_median_mean_over_seed'] for r in a)}
    print(json.dumps({'status':'POSTHOC_DEVELOPMENT_TRACE_AUDIT','images':len(per_image),'groups':groups,'class_summary':summaries,'per_image':per_image,
          'read_file_digest_sha256':digest.hexdigest(),'operating_audit_sha256':sha(args.operating_audit),'auditor_sha256':sha(Path(__file__)),
          'scope':'Development anomalies only; normalized resized-grid coordinate displacement for unrotated 1NN and kept GT/non-GT cells. Non-GT is not verified normal; no normal-query controls, object correspondence, physical alignment or semantic false-match evidence. Three seeds reuse the same images.'},indent=2))


if __name__=='__main__': main()
