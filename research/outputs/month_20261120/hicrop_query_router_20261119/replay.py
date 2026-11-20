"""Query-router replay: exact pooled histogram mixtures, no model inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"hifusion_union_area_20261119"))
from common import BINS, SEEDS, UPPER, key, mask, read, save, setup, sha

MODE = ("visa","mvtec")
SHOTS = (1,2,4,8)
DRAWS = 128
WORLD = {}


def projection(h, boxes, keep):
    sums = np.zeros((448,448),np.float32)
    lo = np.full_like(sums,np.inf)
    hi = np.full_like(sums,-np.inf)
    count = np.zeros((448,448),np.uint8)
    for a,(x0,y0,x1,y1) in zip(h,boxes):
        b = cv2.resize(a,(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
        rows, cols = slice(y0,y1),slice(x0,x1)
        sums[rows,cols] += b
        np.minimum(lo[rows,cols],b,out=lo[rows,cols])
        np.maximum(hi[rows,cols],b,out=hi[rows,cols])
        count[rows,cols] += 1
    assert count.min()>=1
    sums /= count
    sums *= keep
    overlap = (count>=2)&keep
    empty = not bool(overlap.any())
    disagreement = 0. if empty else float(np.quantile(hi[overlap]-lo[overlap], .95, method="linear"))
    return gaussian_filter(sums,4).astype(np.float32),disagreement,empty


def hist(mp, gt, bins):
    scores = np.asarray(mp,dtype=np.float64).ravel()
    idx = (scores * ((bins-1)/UPPER)).astype(np.int32)
    ct = np.bincount(idx)
    ps = np.bincount(idx[gt]) if gt.any() else np.zeros(1,dtype=np.int64)
    return ct,ps


def add(dst, src):
    dst[:len(src)] += src


def difference(f,c):
    out = np.zeros(max(len(c),len(f)),dtype=np.int32)
    out[:len(f)] = f
    out[:len(c)] -= c
    return out


def ap(total,positive):
    total = np.asarray(total,dtype=np.int64)
    positive = np.asarray(positive,dtype=np.int64)
    assert (total>=positive).all() and (positive>=0).all()
    total = total[...,::-1]
    positive = positive[...,::-1]
    num = positive.sum(axis=-1,keepdims=True)
    assert ((num>0)&(num<total.sum(axis=-1,keepdims=True))).all()
    tp,seen = positive.cumsum(axis=-1),total.cumsum(axis=-1)
    precision = np.divide(tp,seen,out=np.zeros_like(tp,dtype=np.float64),where=seen>0)
    return ((positive/num)*precision).sum(axis=-1)


class PerImageHist:
    def __init__(self,bins):
        self.base = np.zeros((2,bins),np.int64) # total, positives
        self.delta = [[],[]]
        self.bins = bins

    def push(self,c,f,gt):
        c,f = hist(c,gt,self.bins),hist(f,gt,self.bins)
        for i in range(2):
            add(self.base[i],c[i])
            self.delta[i].append(difference(f[i],c[i]))

    def pool(self,selection,check=False):
        # Row order: C-only, F-only, disagreement router, 128 random masks.
        cells = []
        width = max(max(map(len,self.delta[0])),np.flatnonzero(self.base[0])[-1]+1)
        for base,ds in zip(self.base,self.delta):
            d = np.zeros((len(ds),width),np.float32)
            for i,x in enumerate(ds):
                d[i,:len(x)] = x
            # Integer additions in a float32 GEMM are exact when absolute partial sums are < 2**24.
            bound = np.abs(d).sum(axis=0,dtype=np.float64)
            large = bound>=2**24
            saved = (selection @ d).astype(np.int64)
            if large.any():
                saved[:,large] = (selection.astype(np.float64) @ d[:,large].astype(np.float64)).astype(np.int64)
            saved += base[None,:width]
            if check:
                for j in (0,1,2,3,selection.shape[0]-1):
                    direct = base[:width].copy()
                    for i in np.flatnonzero(selection[j]):
                        add(direct,ds[i])
                    assert np.array_equal(saved[j],direct)
            cells.append(saved)
        assert (cells[0].sum(axis=1)==cells[0].sum(axis=1)[0]).all()
        assert (cells[1].sum(axis=1)==cells[1].sum(axis=1)[0]).all()
        return ap(*cells)


def identity(m,native,mode,cls):
    v=m["classes"][cls]
    cal=v["seeds"]["0"]["1"]["calibration"]
    ids=v["test"]
    idx=read(native/cls/"index.json")
    known=idx["query_images"]
    assert len(cal)==20 and len(cal+ids)==len(set(cal+ids))
    assert known[:20]==cal and known[-len(ids):]==ids
    assert len(known)==len(set(known)) and (mode=="visa" or known==cal+ids)
    refs={x for s in SEEDS for k in SHOTS for x in v["seeds"][str(s)][str(k)]["references"]}
    assert refs==set(idx["refs"]) and not refs.intersection(cal+ids)
    assert all(cal==v["seeds"][str(s)][str(k)]["calibration"] for s in SEEDS for k in SHOTS)
    return cal,ids


def run(job):
    mode,cls,k,dest,check=job
    m,rows,native,rgb,core,ev,hashes=WORLD[mode]
    file=dest/f"{mode}_k{k}_{cls}.json"
    if file.exists():
        w=read(file)
        assert w["input"]==hashes and w["script"]==sha(Path(__file__)) and w["anchor"]==sha(HERE/"anchors.json")
        return
    cal,ids=identity(m,native,mode,cls)
    if mode=="mvtec":
        # MVTec's GT manifest contains test images only; normal train IDs are in the frozen query manifest.
        assert all(x.startswith(f"{cls}/train/good/") and x not in rows for x in cal)
    else:
        assert all(not rows[x]["label"] for x in cal)
    order=m["shots"].index(k)
    cat_idx=list(m["classes"]).index(cls)
    n=len(ids)
    diss=np.zeros((3,20+n))
    empty=np.zeros_like(diss,dtype=bool)
    score=np.zeros((3,n,2))
    histograms={(s,b):PerImageHist(b) for s in SEEDS for b in BINS}
    grid_hashes=[]
    oracle_checked=False
    for i,im in enumerate(cal+ids):
        p=native/cls/key(im)
        grid_hashes.append((im,sha(p)))
        with np.load(p,allow_pickle=False) as raw:
            assert raw["image"].item()==im
            H,W=raw["H"][:,order],raw["W"][:,order]
            keep,wh=raw["keep"],tuple(raw["wh"].tolist())
        boxes=core.canvas_boxes(*wh)
        fg=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).astype(bool)
        is_test=i>=20
        gt=mask(rgb,rows[im]) if is_test else None
        for s in SEEDS:
            c,diss[s,i],empty[s,i]=projection(H[s],boxes,fg)
            if check and i in (0,20,n+19):
                np.testing.assert_array_equal(c,core.stitch(H[s],wh,keep))
            if not is_test:
                continue
            f=.5*c+.5*core.render_whole(W[s])
            assert np.isfinite(c).all() and np.isfinite(f).all() and min(c.min(),f.min())>=0. and max(c.max(),f.max())<UPPER
            score[s,i-20]=core.top(c),core.top(f)
            for b in BINS:
                histograms[s,b].push(c,f,gt.ravel())
            if check and not oracle_checked and rows[im]["label"]:
                _,nr,_,weights=ev.components(gt)
                for mp in (c,f):
                    for b in BINS:
                        e=ev.PixelHistogram(0,UPPER,b)
                        e.add(mp,gt,weights,nr)
                        tt,pp=hist(mp,gt.ravel(),b)
                        assert np.array_equal(e.positive[:len(pp)],pp) and not e.positive[len(pp):].any()
                        assert np.array_equal((e.positive+e.negative)[:len(tt)],tt) and not (e.positive+e.negative)[len(tt):].any()
                oracle_checked=True
    assert not check or oracle_checked
    oracle=read(HERE/"anchors.json")["records"][mode][cls][str(k)]
    labels=np.array([bool(rows[x]["label"]) for x in ids])
    output=[]
    for s in SEEDS:
        tau=float(np.quantile(diss[s,:20],.95,method="linear"))
        routed=diss[s,20:]>tau
        selected=np.zeros((3+DRAWS,n),np.float32)
        selected[1]=1
        selected[2]=routed
        rng=np.random.default_rng(np.random.SeedSequence([20261119,MODE.index(mode),cat_idx,k,s]))
        random=[]
        for j in range(DRAWS):
            draw=np.sort(rng.choice(n,size=int(routed.sum()),replace=False))
            selected[3+j,draw]=1
            random.append(draw.tolist())
        assert (selected[2:].sum(axis=1)==routed.sum()).all()
        low,high=[histograms[s,b].pool(selected,check) for b in BINS]
        mixed=np.where(selected>0,score[s,:,1],score[s,:,0])
        auc=np.array([roc_auc_score(labels,q) for q in mixed],np.float64)
        values=oracle[str(s)]
        errors={"C_auc":abs(auc[0]-values["C_auc"]),"F_auc":abs(auc[1]-values["F_auc"]),
                "C_ap":abs(high[0]-values["C_ap"]),"F_ap":abs(high[1]-values["F_ap"])}
        assert max(errors["C_auc"],errors["F_auc"])<=1.e-12,(mode,cls,k,s,errors)
        assert max(errors["C_ap"],errors["F_ap"])<=.001,(mode,cls,k,s,errors)
        output.append({"seed":s,"n_test":n,"n_fusion":int(routed.sum()),"threshold":tau,
                       "empty_cal":int(empty[s,:20].sum()),"empty_test":int(empty[s,20:].sum()),
                       "n_fusion_normal":int((routed&~labels).sum()),"n_fusion_abnormal":int((routed&labels).sum()),
                       "n_normal":int((~labels).sum()),"n_abnormal":int(labels.sum()),
                       "anchor_errors":errors,"ap_high":high.tolist(),"ap_low":low.tolist(),"image_auroc":auc.tolist(),
                       "random_assignment_indices":random,"router_fusion_indices":np.flatnonzero(routed).tolist(),
                       "calibration_disagreement":diss[s,:20].tolist(),"test_disagreement":diss[s,20:].tolist()})
    save(file,{"dataset":mode,"class":cls,"k":k,"input":hashes,"grid_sha256_per_query":grid_hashes,
               "cell":output,"anchor":sha(HERE/"anchors.json"),"script":sha(Path(__file__)),"protocol":sha(HERE/"PROTOCOL.md")})
    print("ROUTER_COMPLETE",mode,k,cls,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for mode in MODE:
        WORLD[mode]=setup(mode)
    missing=[]
    jobs=[]
    for mode in MODE:
        m,_,native,*_=WORLD[mode]
        for c in m["classes"]:
            cal,ids=identity(m,native,mode,c)
            missing.extend(str(native/c/key(x)) for x in cal+ids if not (native/c/key(x)).is_file())
        jobs.extend((mode,c,k,a.out,a.smoke) for k in SHOTS for c in m["classes"])
    assert not missing,missing
    if a.smoke:
        jobs=[("visa","candle",4,a.out,True),("mvtec","bottle",4,a.out,True)]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=2 if a.smoke else a.workers) as pool:
        for _ in pool.map(run,jobs):
            pass
    files=[f"{m}_k{k}_{c}.json" for m,c,k,_,_ in jobs]
    save(a.out/"production_receipt.json",{"status":"SMOKE_COMPLETE" if a.smoke else "REPLAY_COMPLETE",
         "file_sha256":{f:sha(a.out/f) for f in files},"inputs":{d:WORLD[d][-1] for d in MODE},
         "new_encoder_forwards":0,"seconds":time.monotonic()-started,"random_draws":DRAWS,
         "anchor":sha(HERE/"anchors.json"),"protocol":sha(HERE/"PROTOCOL.md"),"script":sha(Path(__file__))})
