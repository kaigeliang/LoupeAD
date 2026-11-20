"""Post-hoc paired analysis on the complete 4-shot macaroni2 test set."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
sys.path.insert(0,str(BASE/"p3_native_crop6_v1_20261023"))
import pilot_core as core

RUNTIME = BASE/"hiad_course_20261117/course_runtime"
DATA = BASE/"hiad_course_20261117/data"
STAGES = ("whole_unmasked","crop_unmasked","fusion_unmasked","whole_masked","crop_masked","fusion_masked","whole_unmasked_unsmoothed","crop_unmasked_unsmoothed")


def native_defect_rank(grid, area):
    # Conditional probability that a defect pixel's native patch ranks above a
    # background pixel's patch in the same view. Fractional GT weights handle tiny defects.
    values = grid.ravel()
    a = np.clip(area.astype(np.float64).ravel(),0,1)
    if a.sum()==0 or (1-a).sum()==0:
        return None
    order=np.argsort(values)
    score=values[order]
    cut=np.r_[0,np.flatnonzero(np.diff(score))+1]
    p=np.add.reduceat(a[order],cut)
    n=np.add.reduceat(1-a[order],cut)
    return float(p @ (np.cumsum(n)-.5*n) / (p.sum()*n.sum()))


def assess(mp, gt):
    a=mp.ravel()
    index=np.argpartition(a,-2007)[-2007:]
    out={"image_score":float(a[index].mean(dtype=np.float64))}
    if gt is not None and gt.any():
        n=int(gt.ravel()[index].sum())
        out.update(top_defect_fraction=n/2007,defect_recall=n/int(gt.sum()),max_in_gt=float(a[gt.ravel()].max()))
    return out


def analyze(job):
    model,s=job
    cv2.setNumThreads(1)
    data=core.read(RUNTIME/"full_manifest.json")["samples"]
    meta={r["image"]:r for r in data}
    ids=core.read(RUNTIME/"course_manifest.json")["classes"]["macaroni2"]["test"]
    with np.load(HERE/(model+"_raw.npz")) as z:
        assert z["ids"].tolist()==ids
        whole,crop,wh,keeps=z["whole"][:,s],z["crop"][:,s],z["wh"],z["keep"]
    measurements=[]
    for im,w,c,size,keep in zip(ids,whole,crop,wh,keeps):
        size=tuple(map(int,size))
        row=meta[im]
        record=dict(model=model,seed=s,image=im,label=bool(row["label"]))
        gt=None
        if row["label"]:
            path=DATA/row["mask"]
            assert core.sha(path)==row["mask_audit"]["sha256"]
            with Image.open(path) as f:
                mask=f.convert("L")
                assert mask.size==size
                gt=np.asarray(mask.resize((448,448),Image.Resampling.NEAREST))>0
                source=np.asarray(mask)>0
            assert gt.any()
            support=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).astype(bool)
            record["gt_retained"]=float(support[gt].mean())
            record["mask_pixel_fraction"]=float(support.mean())
            areas=cv2.resize(source.astype(np.float32),(32,32),interpolation=cv2.INTER_AREA)
            record["native_whole"]=native_defect_rank(w,areas)
            ranks=[]
            for grid,(x0,y0,x1,y1) in zip(c, core.boxes(*size)):
                pixels=source[y0:y1,x0:x1]
                if pixels.any():
                    a=cv2.resize(pixels.astype(np.float32),(32,32),interpolation=cv2.INTER_AREA)
                    ranks.append((native_defect_rank(grid,a),pixels.sum()))
            record["native_crop"]=float(np.average([a for a,_ in ranks],weights=[b for _,b in ranks]))
        wu=core.render_whole(w)
        cu=core.stitch(c,size,np.ones_like(keep))
        wm=core.render_whole(w*keep)
        cm=core.stitch(c,size,keep)
        raw_whole=cv2.resize(w,(448,448),interpolation=cv2.INTER_LINEAR)
        total=np.zeros((448,448),np.float32)
        count=np.zeros_like(total)
        for grid,(x0,y0,x1,y1) in zip(c,core.canvas_boxes(*size)):
            total[y0:y1,x0:x1]+=cv2.resize(grid,(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
            count[y0:y1,x0:x1]+=1
        assert count.min()>=1
        raw_crop=total/count
        for stage,mp in zip(STAGES,(wu,cu,.5*wu+.5*cu,wm,cm,.5*wm+.5*cm,raw_whole,raw_crop)):
            measurements.append({**record,"stage":stage,**assess(mp,gt)})
    return measurements


def main():
    v2=core.read(HERE.parent/"v2_cells.json")["records"]
    v3=core.read(HERE.parent/"main/results.json")["fresh_records"]
    results={}
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in pool.map(analyze,[(m,s) for m in ("v2","v3") for s in range(3)]):
            rows.extend(group)
    for m in ["v2","v3"]:
        res={}
        for stage in STAGES:
            seed_results=[]
            for s in range(3):
                cohort=[r for r in rows if r["model"]==m and r["seed"]==s and r["stage"]==stage]
                positives=[r for r in cohort if r["label"]]
                assert len(cohort)==200 and len(positives)==100
                auc=roc_auc_score([r["label"] for r in cohort],[r["image_score"] for r in cohort])
                if stage=="fusion_masked":
                    ref=next(r for r in (v2 if m=="v2" else v3) if r["class"]=="macaroni2" and r["seed"]==s and r["arm"]==("original_hi_full" if m=="v2" else "v3_hi"))
                    assert abs(auc-ref["image_auroc"])<1e-10,(m,s,auc,ref)
                metrics={f:float(np.mean([r[f] for r in positives])) for f in ("native_whole","native_crop","top_defect_fraction","defect_recall","gt_retained","mask_pixel_fraction")}
                metrics.update(image_auroc=float(auc),fully_masked=sum(r["gt_retained"]==0 for r in positives),fully_retained=sum(r["gt_retained"]==1 for r in positives))
                seed_results.append(metrics)
            res[stage]={key:float(np.mean([v[key] for v in seed_results])) for key in seed_results[0]}
            res[stage]["seeds"]=seed_results
        results[m]=res
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/"per_image.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    core.save(HERE/"diagnosis.json",{"models":results,"parity":core.read(HERE/"parity.json"),"raw_stage":"within-view, tie-corrected defect versus background patch AUROC, fractional original-mask coverage per 32x32 patch; overlapping crop views weighted by defect pixel count","stage_scoring":"448 projection and original sigma4 smoothing, unchanged in matched mask-on/off comparisons; fraction/recall averaged per anomalous image; macro over three seeds","seeds":[0,1,2],"test_normals":100,"test_anomalies":100})
    for m,v in results.items():
        print(m,"native",v[STAGES[0]]["native_whole"],v[STAGES[0]]["native_crop"])
        for stage,a in v.items():print(stage,*[round(a[k],5) for k in ("image_auroc","top_defect_fraction","defect_recall","gt_retained","fully_masked","fully_retained")])

if __name__=="__main__":
    main()
