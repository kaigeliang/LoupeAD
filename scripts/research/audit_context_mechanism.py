"""Same-task verification via pixel rectangles and rank sums, not producer helpers."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();P=a.root
def load(name):return json.loads((P/name).read_text())
def sha(name):return hashlib.sha256((P/name).read_bytes()).hexdigest()
s=load('selection.json');pts=load('result/points.json');ev=load('evaluation.json');receipt=load('result/receipt.json')
assert sha('result/matches.json')==receipt['matches_sha256']==ev['matches_sha256']
assert sha('visual_annotations.json')==ev['annotation_sha256']
assert sha('blind_key.json')==ev['blind_key_sha256']
ids={p['image_id'] for p in pts};assert len(ids)==16 and not (ids & set(s['excluded_ids']))
assert not (ids & {r['image_id'] for r in s['donors']})
assert not ({p['metadata']['source_image_file_sha256'] for p in pts}&{r['source_image_file_sha256'] for r in s['donors']})
counts=[]
for q in pts:
    if not q['label']:continue
    mp=q['image_id'].replace('/Images/','/Masks/').replace('.JPG','.png')
    remote_hash=next(h for path,h in receipt['GT_mask_hashes'].items() if path.endswith('/'+mp))
    assert sha('raw/'+mp)==remote_hash
    im=Image.open(P/'raw'/mp).convert('L');candidates=[]
    for t,box in enumerate(q['metadata']['boxes_native_half_open']):
        m=np.asarray(im.crop(box).resize((448,448),Image.Resampling.NEAREST))>0
        integ=np.pad(m.astype(np.int64).cumsum(0).cumsum(1),((1,0),(1,0)))
        def area(x0,y0,x1,y1):return int(integ[y1,x1]-integ[y0,x1]-integ[y1,x0]+integ[y0,x0])
        for r in range(2,30):
            for c in range(2,30):
                center=area(c*14,r*14,(c+1)*14,(r+1)*14)
                if not center:continue
                outer=area((c-2)*14,(r-2)*14,(c+3)*14,(r+3)*14)-area((c-1)*14,(r-1)*14,(c+2)*14,(r+2)*14)
                candidates.append((center,outer,[t,r,c]))
    clean=[x for x in candidates if x[1]==0]
    best=sorted(clean or candidates,key=lambda x:(-x[0],x[1],x[2]))[0]
    assert best[2]==q['cell'] and abs(best[0]/196-q['center_GT_fraction'])<1e-12
    assert abs(best[1]/3136-q['ring_GT_fraction'])<1e-12
    counts.append(dict(point_id=q['point_id'],GT_positive_complete_cells=len(candidates),clean_GT_ring_candidates=len(clean)))
for arm in ['ContextNormal','CenterNormal']:
    values=sorted((r[arm]['R'],r['label']) for r in ev['rows'])
    rank_sum=0.;i=0
    while i<len(values):
        j=i+1
        while j<len(values) and values[j][0]==values[i][0]:j+=1
        rank_sum+=sum(v[1] for v in values[i:j])*((i+1+j)/2)
        i=j
    auc=(rank_sum-8*9/2)/64
    assert auc==ev['all_point_metrics'][arm]['AUROC']
out=dict(status='SAME_TASK_CHECK_PASS_NOT_INDEPENDENT_REVIEW',selection_and_hash_checks=True,
         pixel_integral_GT_selection_checks=counts,rank_sum_AUROC_checks=True,
         feature_pairing_FP64_check=receipt['selected_donor_FP64_distance_max_error'],
         evaluation_sha256=sha('evaluation.json'),annotations_sha256=sha('visual_annotations.json'))
(P/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
