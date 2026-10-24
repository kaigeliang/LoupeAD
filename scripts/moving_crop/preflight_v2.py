"""CPU product-envelope coverage and out-of-bounds qualification, no test images."""
import sys,json,hashlib,subprocess,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from scripts.moving_crop.geometry_v2 import ROOT,locate_center,boxes,safe_support
sys.path.insert(0,str(ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'))
from geometry import stress_rgb,shift_offsets
ENTRY=ROOT/'research/outputs/p3_crop_boundary_v1/moving_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    dest=ENTRY/'geometry_v2_receipt.json';assert not dest.exists()
    p=json.loads((ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b2_protocol.json').read_text())
    labels=json.loads((ENTRY/'normal_product_boxes.json').read_text());assert labels['status']=='MODEL_VISUALLY_REVIEWED'
    centers={};raw={}
    for r in labels['rows']:
        path=ROOT/'cache/normal_rgb'/r['image'];assert sha(path)==r['rgb_sha256']
        rgb=np.asarray(Image.open(path).convert('RGB'));raw[r['image']]=rgb
        c,why=locate_center(rgb);assert not why;centers[r['image']]=c
    fixed=np.median([centers[i] for i in p['fit_ids']],axis=0)
    rows=[]
    for r in labels['rows']:
        im=r['image'];rgb=raw[im];h,w=rgb.shape[:2];role='fit' if im in p['fit_ids'] else 'validation' if im in p['validation_ids'] else 'reference'
        for condition in ('clean','dim_070','bright_130','shift_12_m8'):
            source=stress_rgb(rgb,condition);c,why=locate_center(source)
            delta=np.array(shift_offsets(w,h))*448/np.array([w,h]) if condition=='shift_12_m8' else np.zeros(2)
            b=np.array(r['box_448'])+np.tile(delta,2)
            x,y,x1,y1=np.rint(b).astype(int);target=np.zeros((448,448),bool);target[max(0,y):min(448,y1),max(0,x):min(448,x1)]=True
            for mode,center in [('static',fixed),('moving',c)]:
                bs=boxes(center,(w,h)) if center is not None else None
                reject=bool(why or bs is None);support=safe_support(bs,(w,h)) if not reject else np.zeros((448,448),bool)
                rows.append(dict(image=im,role=role,condition=condition,mode=mode,center=list(map(float,center)) if center is not None else None,boxes=bs,reject=reject,reasons=why+(['out_of_bounds'] if bs is None else []),safe_box_coverage=float((support&target).sum()/target.sum()),effective_whole_fallback_coverage=1. if reject else float((support&target).sum()/target.sum())))
    checks=[]
    for role in ('fit','validation','reference'):
        for condition in ('clean','dim_070','bright_130','shift_12_m8'):
            for mode in ('static','moving'):
                rr=[r for r in rows if (r['role'],r['condition'],r['mode'])==(role,condition,mode)];accepted=[r for r in rr if not r['reject']]
                checks.append(dict(role=role,condition=condition,mode=mode,n=len(rr),reject=sum(r['reject'] for r in rr),min_accepted_coverage=min([r['safe_box_coverage'] for r in accepted],default=0),PASS=bool(accepted) and sum(r['reject'] for r in rr)/len(rr)<=.05 and min(r['safe_box_coverage'] for r in accepted)>=.99))
    result=dict(status='PASS' if all(c['PASS'] for c in checks) else 'NO_GO',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),geometry_sha256=sha(ROOT/'scripts/moving_crop/geometry_v2.py'),annotation_sha256=sha(ENTRY/'normal_product_boxes.json'),fixed_center=list(fixed),checks=checks,rows=rows,limitation='Model-reviewed conservative boxes, already-exposed normal development; not human gold, OOD or anomaly detection evidence.')
    dest.write_text(json.dumps(result,indent=2)+'\n');print(result['status'],fixed);print([c for c in checks if not c['PASS']])
if __name__=='__main__':main()
