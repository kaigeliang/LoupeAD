"""Score native 4/8-shot VisA predictions using the frozen 448 and native-resolution metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT=Path(__file__).resolve().parent
EXT=ROOT/"extension"
PUB=ROOT/"public"
CELLS=((4,42),(4,43),(4,44),(8,42),(8,43),(8,44))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def csv_out(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def seal():
    from importlib.util import spec_from_file_location,module_from_spec
    fp=PUB/"author/fuse.py"
    assert sha(fp)=="c03355c73ebe4aa29c6ab0c36a41125a1b6018002a6fb579b5f71dcb6f36951b"
    sp=spec_from_file_location("author_fusion",fp)
    author=module_from_spec(sp)
    sp.loader.exec_module(author)
    oldseal=read(PUB/"metrics/seal.json")["classes"]
    classes=read(EXT/"manifest.json")["classes"]
    sealed={}
    for c,m in classes.items():
        pred=EXT/"predictions"/c
        old=PUB/"predictions"/c
        dec=EXT/"decisions"/c
        r=read(pred/"complete.json")
        o=read(old/"complete.json")
        dt=read(dec/"complete.json")
        assert sha(old/"complete.json")==oldseal[c] and r["cells"]==m["cells"]
        assert all(sha(p/n)==v for p,rec in ((pred,r),(old,o)) for n,v in rec["files"].items())
        assert sha(dec/"logits.npz")==dt["logits"]
        with np.load(pred/"scores.npz") as v, np.load(old/"scores.npz") as b, np.load(dec/"logits.npz") as d:
            ids=v["ids"].tolist()
            assert ids==b["ids"].tolist()==d["ids"].tolist()==m["test"]
            new=v["scores"];base=b["scores"][:,:,b["methods"].tolist().index("hicrop")]
            logits=d["logits"];seconds=d["seconds"]
        assert logits.shape==(len(ids),7)
        groups=dt["identity"]["groups"]
        vals=np.empty((len(ids),len(CELLS),2),np.float64)
        replay=[]
        for j,(k,s) in enumerate(CELLS):
            zfree=logits[:,0]
            pair=logits[:,1+2*(s-42):3+2*(s-42)]
            zref=pair.mean(1) if k==8 else pair[:,0]
            if k==4 and s!=44:
                idx=next(b for b,x in enumerate(o["cells"]) if (x["k"],x["seed"])==(k,s))
                vis=base[:,idx]
                cell=o["cells"][idx]
                ref=cell["references"]
                release_path=PUB/"decisions"/f"{c}_k4_s{s}.npz"
                assert sha(release_path)==cell["decisions"]
                with np.load(release_path) as release:
                    assert release["ids"].tolist()==ids
                    replay.append(np.stack((zfree,release["z_free"],zref,release["z_ref"]),1))
            else:
                idx=next(b for b,x in enumerate(r["cells"]) if (x["k"],x["seed"])==(k,s))
                vis=new[:,idx]
                ref=r["cells"][idx]["references"]
            offset=2*(s-42)
            assert ref==(groups[offset] if k==4 else groups[offset]+groups[offset+1])
            vals[:,j,0]=vis
            vals[:,j,1]=author.gate_score(vis,(zfree+zref)*.5,.5)
        out=EXT/"metrics"/"sealed"
        out.mkdir(parents=True,exist_ok=True)
        path=out/(c+".npz")
        np.savez_compressed(path,ids=ids,cells=CELLS,scores=vals,replay=np.stack(replay,axis=1),seconds=seconds)
        sealed[c]=dict(array=sha(path),local=sha(pred/"complete.json"),old=sha(old/"complete.json"),
                       decision=sha(dec/"complete.json"))
    write(EXT/"metrics/seal.json",dict(classes=sealed,manifest=sha(EXT/"manifest.json"),
          protocol=sha(ROOT/"extension_protocol.md"),code=sha(__file__)))


def inputs(c):
    seal=read(EXT/"metrics/seal.json")
    entry=seal["classes"][c]
    vp=EXT/"predictions"/c
    old=PUB/"predictions"/c
    assert sha(vp/"complete.json")==entry["local"] and sha(old/"complete.json")==entry["old"]
    path=EXT/"metrics/sealed"/(c+".npz")
    assert sha(path)==entry["array"]
    with np.load(path) as d:
        ids=d["ids"].tolist()
        values=d["scores"]
        assert d["cells"].tolist()==[list(v) for v in CELLS]
    maps=np.load(vp/"heat.npy",mmap_mode="r")
    cells=read(vp/"complete.json")["cells"]
    return ids,values,maps,[(x["k"],x["seed"]) for x in cells]


def full_truth():
    root=ROOT.parent/"hiad_course_20261117"
    path=root/"course_runtime/full_manifest.json"
    assert sha(path)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    return root/"data",{v["image"]:(v["label"],v.get("mask"),(v.get("mask_audit") or {}).get("sha256"))
                        for v in read(path)["samples"] if v["official_split"]=="test"}


def common(c):
    from evaluate import PIX,RUNTIME,f1_hist
    from public_evaluate import module,rank
    import cv2
    cv2.setNumThreads(1)
    ids,vals,maps,cells=inputs(c)
    rgb,truth=full_truth()
    y=np.array([truth[n][0] for n in ids],bool)
    px=module("histogram",RUNTIME/"crop6_evaluate.py")
    hi=maps.max(axis=(0,2,3))*1.0001+1e-8
    hist=[[px.PixelHistogram(0.,float(x),b) for b in (65536,131072)] for x in hi]
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,path,h=truth[n]
            assert sha(rgb/path)==h
            with Image.open(rgb/path) as im:
                gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,count,_,w=px.components(gt)
        for j,pair in enumerate(hist):
            for h in pair:h.add(maps[i,j],gt,w,count)
    with (PUB/"metrics/per_class_seed.csv").open() as stream:
        old={(int(r["k"]),int(r["seed"])):r for r in csv.DictReader(stream) if r["category"]==c and r["method"]=="hicrop"}
    rows=[];errors=[]
    for j,cell in enumerate(CELLS):
        if cell in cells:
            a=cells.index(cell)
            pair=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hist[a]]
            pv={m:float(pair[0][m]) for m in PIX}
            errors.append(max(abs(pair[0][m]-pair[1][m]) for m in PIX))
        else:
            pv={m:float(old[cell][m]) for m in PIX}
        images=rank(y,vals[:,j])
        for label,im in zip(("visual","image_verdict"),images,strict=True):
            rows.append(dict(dataset="visa",category=c,k=cell[0],seed=cell[1],method=label,**im,**pv))
    write(EXT/"metrics/common"/(c+".json"),dict(rows=rows,bin_delta=max(errors),
          seal=sha(EXT/"metrics/seal.json")))


def native(c):
    import cv2
    import torch
    from torch.nn.functional import interpolate
    from flownomaly.metrics import PixelMetrics,image_metrics
    torch.set_num_threads(2);cv2.setNumThreads(1)
    ids,vals,maps,cells=inputs(c)
    rgb,truth=full_truth()
    sizes=[]
    def up(i,shape):
        return interpolate(torch.from_numpy(np.array(maps[i]))[:,None],size=shape,
                           mode="bilinear",align_corners=False)[:,0].numpy()
    lo=np.full(len(cells),np.inf);hi=-lo
    for i,n in enumerate(ids):
        with Image.open(rgb/n) as im:sizes.append((im.height,im.width))
        x=up(i,sizes[-1])
        lo=np.minimum(lo,x.min((1,2)));hi=np.maximum(hi,x.max((1,2)))
    accum=[PixelMetrics(float(a),float(b)) for a,b in zip(lo,hi,strict=True)]
    y=[]
    for i,n in enumerate(ids):
        label,p,h=truth[n];y.append(int(label))
        gt=np.zeros(sizes[i],np.uint8)
        if label:
            assert sha(rgb/p)==h
            with Image.open(rgb/p) as im:gt=np.where(np.asarray(im.convert("L"))>0,255,0).astype(np.uint8)
            assert gt.shape==sizes[i]
        x=up(i,sizes[i])
        for a,hist in enumerate(accum):hist.add(x[a],gt)
    px={cell:h.result() for cell,h in zip(cells,accum,strict=True)}
    old=read(ROOT/"flow/visa/cells"/(c+".json"))["rows"]
    for row in old:
        key=row["k"],row["seed"]
        if key in CELLS and key not in px:
            px[key]=dict(auroc=row["pixel_auroc"],aupro=row["aupro_030"],f1=row["pixel_f1"])
    rows=[]
    for j,cell in enumerate(CELLS):
        for a,name in enumerate(("visual","image_verdict")):
            rate=image_metrics(vals[:,j,a].tolist(),y);seg=px[cell]
            rows.append(dict(dataset="visa",category=c,k=cell[0],seed=cell[1],method=name,
                    image_auroc=rate["auroc"],image_aupr=rate["aupr"],image_f1=rate["f1"],
                    pixel_auroc=seg["auroc"],aupro_030=seg["aupro"],pixel_f1=seg["f1"]))
    write(EXT/"metrics/native"/(c+".json"),dict(rows=rows,seal=sha(EXT/"metrics/seal.json")))


def summarize():
    from collections import defaultdict
    out=EXT/"metrics"
    cats=sorted(read(out/"seal.json")["classes"])
    for mode in ("native","common"):
        cells=[read(out/mode/(c+".json")) for c in cats]
        assert all(v["seal"]==sha(out/"seal.json") for v in cells)
        raw=[r for v in cells for r in v["rows"]]
        assert len(raw)==len(cats)*len(CELLS)*2
        csv_out(out/mode/"per_class_seed.csv",raw)
        fields=[f for f in raw[0] if f not in ("dataset","category","k","seed","method","tp","fp","pos","neg")]
        rows=raw
        for keys,file in ((("dataset","k","method","seed"),"per_seed"),(("dataset","k","method"),"summary")):
            groups=defaultdict(list)
            for r in rows:groups[tuple(r[k] for k in keys)].append(r)
            rows=[dict(zip(keys,key),**{m:float(np.mean([r[m] for r in v])) for m in fields})
                  for key,v in sorted(groups.items())]
            assert all(len(v)==(len(cats) if file=="per_seed" else 3) for v in groups.values())
            csv_out(out/mode/(file+".csv"),rows)
    data=[];timing=[]
    for c in cats:
        with np.load(out/"sealed"/(c+".npz")) as d:
            data.append(d["replay"].reshape(-1,4));timing.extend(d["seconds"].tolist())
    replay=np.concatenate(data)
    errors={}
    for i,name in ((0,"free"),(2,"conditioned")):
        err=np.abs(replay[:,i]-replay[:,i+1])
        errors[name]=dict(median=float(np.median(err)),p95=float(np.quantile(err,.95)),maximum=float(err.max()),
                          corr=float(np.corrcoef(replay[:,i],replay[:,i+1])[0,1]),
                          sign_agreement=float(np.mean((replay[:,i]>0)==(replay[:,i+1]>0))))
    write(out/"verified.json",dict(cells=len(cats)*len(CELLS),nat_queries=len(timing),release_pairs=len(replay),logit_errors=errors,
          median_seconds_for_seven_logits=float(np.median(timing)),seal=sha(out/"seal.json"),
          native=sha(out/"native/summary.csv"),common=sha(out/"common/summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","common","native","finish"))
    p.add_argument("--categories",nargs="+")
    a=p.parse_args()
    if a.action=="seal":seal()
    elif a.action=="finish":summarize()
    else:
        for c in a.categories or sorted(read(EXT/"metrics/seal.json")["classes"]):
            (common if a.action=="common" else native)(c)
            print("EXTENSION_EVALUATED",a.action,c,flush=True)
