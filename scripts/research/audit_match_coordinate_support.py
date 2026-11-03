"""Normal-only qualification of pooled nearest-match coordinate fields.

Usage: script BASE MATCH_DIR REFERENCES EXPECTED_RECEIPT_SHA NEW_OUTPUT
No GT, classifier, thresholds, encoder or GPU. A triangle uses top-left/right/down.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
bp,mroot,rp=map(Path,sys.argv[1:4]);expected=sys.argv[4];out=Path(sys.argv[5])
assert not out.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(mroot/'receipt.json')==expected
b=json.loads(bp.read_text());refs=json.loads(rp.read_text())['records']
files={r['image']:r for r in json.loads((mroot/'receipt.json').read_text())['records']}
rows=[]
for c in b['cases']:
    if c['label']:continue
    rr=[r for r in refs if r['category']==c['category']];assert len(rr)==32
    names={name:i for i,name in enumerate(sorted({r['image'] for r in rr}))}
    image_ids=np.array([names[r['image']] for r in rr])
    path=mroot/files[c['image']]['file'];assert sha(path)==files[c['image']]['sha256']
    with np.load(path) as z:idx=z['index'].reshape(32,32)
    assert idx.min()>=0 and idx.max()<32768
    view=idx//1024;image=image_ids[view];token=idx%1024
    same_view=(view[:-1,:-1]==view[:-1,1:])&(view[:-1,:-1]==view[1:,:-1])
    same_image=(image[:-1,:-1]==image[:-1,1:])&(image[:-1,:-1]==image[1:,:-1])
    xy=np.stack([token%32,token//32],axis=-1)
    a=xy[:-1,1:]-xy[:-1,:-1];d=xy[1:,:-1]-xy[:-1,:-1]
    det=a[...,0]*d[...,1]-a[...,1]*d[...,0]
    rows.append(dict(image=c['image'],category=c['category'],triangles=961,same_view=int(same_view.sum()),same_reference=int(same_image.sum()),mixed_reference=int((~same_image).sum()),same_reference_mixed_rotation=int((same_image&~same_view).sum()),same_view_negative=int(((det<0)&same_view).sum()),same_view_zero=int(((det==0)&same_view).sum()),same_view_positive=int(((det>0)&same_view).sum())))
assert len(rows)==602
summaries=[]
for cat in sorted({r['category'] for r in rows}):
    rs=[r for r in rows if r['category']==cat]
    counts={k:sum(r[k] for r in rs) for k in ('triangles','same_view','same_reference','mixed_reference','same_reference_mixed_rotation','same_view_negative','same_view_zero','same_view_positive')}
    summaries.append(dict(category=cat,n=len(rs),counts=counts,median_same_view_fraction=float(np.median([r['same_view']/961 for r in rs])),median_mixed_reference_fraction=float(np.median([r['mixed_reference']/961 for r in rs]))))
# Exact algebra: one physical identity triangle represented in two rotated charts.
canonical=[[0,0],[1,0],[0,1]];mixed=[[0,0],[30,31],[31,30]]
det2=lambda q:(q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[1][1]-q[0][1])*(q[2][0]-q[0][0])
assert det2(canonical)==1 and det2(mixed)==-61
result=dict(status='COORDINATE_SUPPORT_DIAGNOSIS_ONLY',source_sha256=sha(bp),references_sha256=sha(rp),matching_receipt_sha256=expected,script_sha256=sha(__file__),rows=rows,summaries=summaries,algebra=dict(canonical=canonical,mixed_rotation_charts=mixed,canonical_det=1,uncorrected_mixed_det=-61,scope='Abstract32grid 180-degree rotation counterexample, not author or OpenCV implementation replay.'),limits=['No abnormal images or GT read; no discrimination result.','Different reference images require semantic correspondence, not just angle unrotation.','Same-view negative/zero determinant may result from nearest-neighbor quantization, repeated texture or ambiguity; not physical topology ground truth.','No threshold/gate or learned method; raw pooled coordinates do not define a single registration field.'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summaries))
