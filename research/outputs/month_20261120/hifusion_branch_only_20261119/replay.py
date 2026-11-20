from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "hifusion_union_area_20261119"))
from common import BINS, KLI, SEEDS, UPPER, key, mask, read, save, setup, sha

names = ("q0r0", "q0r1", "q1r0", "q1r1")
groups = ("normal", "defect", "tiny")
out = here / "cells"
out.mkdir(exist_ok=True)

def regions(box, support, gt, tiny):
    x0, y0, x1, y1 = box
    centers = (np.arange(32) + .5) / 32
    xy = np.ix_((y0 + centers*(y1-y0)).astype(int), (x0 + centers*(x1-x0)).astype(int))
    return np.stack([support[xy] & area[xy] for area in (~gt, gt, tiny)])

def run(job):
    k, cls = job
    mf, metadata, source, rgb, core, ev, hashes = setup("visa")
    ki = mf["shots"].index(k)
    folder = KLI/"query_reference_factorial_20261118"/f"k{k}"
    archive = read(KLI/"hifusion_union_area_20261119"/"union"/f"k{k}_{cls}.json")
    digest = {name:(orig, cross) for name, orig, cross in archive["input_files"]}
    assert archive["source_hashes"] == hashes and archive["factorial_seal_sha256"] == sha(folder/"complete.json")
    ids = mf["classes"][cls]["test"]
    assert set(digest)==set(ids)
    scores = np.empty((len(ids),3,4))
    counts = np.zeros((3,2,3,3), dtype=np.int64)
    hist = {(s,a):[ev.PixelHistogram(0,UPPER,b) for b in BINS] for s in SEEDS for a in range(4)}
    for i,name in enumerate(ids):
        gt = mask(rgb,metadata[name])
        cc,n,area,weights = ev.components(gt)
        tiny = gt & (area[cc] <= 200)
        p,q = source/cls/key(name), folder/cls/key(name)
        assert (sha(p),sha(q))==digest[name]
        with np.load(p,allow_pickle=False) as raw, np.load(q,allow_pickle=False) as cross:
            assert raw["image"].item()==cross["image"].item()==name
            keep=raw["keep"].astype(bool)
            wh=tuple(raw["wh"].tolist())
            grids=[raw["W"][:,ki],cross["u01"],cross["u10"],cross["u11"]]
        support = np.repeat(np.repeat(keep,14,axis=0),14,axis=1)
        whole=regions((0,0,448,448),support,gt,tiny)
        windows=np.stack([regions(b,support,gt,tiny) for b in core.canvas_boxes(*wh)],axis=1)
        for s in SEEDS:
            for j,subset in enumerate((whole,windows)):
                own,other=(grids[0][s],grids[1][s]) if j==0 else (grids[3][s],grids[2][s])
                for g,select in enumerate(subset):
                    diff = own[select]-other[select]
                    counts[s,j,g] += [diff.size,np.count_nonzero(diff<0),np.count_nonzero(diff==0)]
            for a,grid in enumerate(grids):
                mp=core.render_whole(grid[s]) if a<2 else core.stitch(grid[s],wh,keep)
                scores[i,s,a]=core.top(mp)
                for h in hist[s,a]:
                    h.add(mp,gt,weights,n)
    rec=[]; src=[]
    y=[metadata[z]["label"] for z in ids]
    for s in SEEDS:
        for a,arm in enumerate(names):
            low,high=[h.result()["pixel_ap"] for h in hist[s,a]]
            rec.append(dict(seed=s,arm=arm,pixel_ap=low,pixel_ap_131072=high,image_auroc=float(roc_auc_score(y,scores[:,s,a]))))
        for j,view in enumerate(("whole","window")):
            for g,group in enumerate(groups):
                total,same,ties=map(int, counts[s,j,g])
                src.append(dict(seed=s,view=view,group=group,total=total,same=same,ties=ties))
    anchors=read(folder.parent/f"k{k}_metrics"/"results.json")["records"]
    anchored={r['seed']:r for r in anchors if r['arm']=='q0r0' and r['class']==cls}
    for r in rec:
        if r['arm']=='q0r0':
            assert all(abs(r[m]-anchored[r['seed']][m])<1e-9 for m in ('pixel_ap','image_auroc'))
    save(out/f"k{k}_{cls}.json",dict(k=k,category=cls,records=rec,sources=src,inputs=hashes,archive_sha256=sha(KLI/"hifusion_union_area_20261119"/"union"/f"k{k}_{cls}.json"),protocol=sha(here/'PROTOCOL.md'),script=sha(Path(__file__))))
    print(k,cls,flush=True)

if __name__=="__main__":
    mf=read(KLI/"course_runtime/course_manifest.json")
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run, [(k,c) for k in (1,2,4,8) for c in mf["classes"]]))
