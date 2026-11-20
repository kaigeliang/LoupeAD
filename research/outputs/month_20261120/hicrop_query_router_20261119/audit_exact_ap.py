"""Audit histogram AP against exact pooled raw-score ranking on the presmoke bottle cell."""
import numpy as np
from replay import Path, key, mask, read, save, setup, sha


def main():
    m, rows, native, rgb, core, _, _ = setup("mvtec")
    k, s, c = 4, 0, "bottle"
    p = Path("smoke_v3/mvtec_k4_bottle.json")
    srow = read(p)["cell"][s]
    images = m["classes"][c]["test"]
    shape = len(images), 448**2
    maps = np.empty((2,*shape),np.float32)
    y = np.empty(shape,bool)
    for i,img in enumerate(images):
        path = native/c/key(img)
        with np.load(path,allow_pickle=False) as o:
            assert o["image"].item()==img
            kidx=m["shots"].index(k)
            w=core.render_whole(o["W"][s,kidx])
            h=core.stitch(o["H"][s,kidx],tuple(o["wh"].tolist()),o["keep"])
        maps[0,i]=h.ravel()
        maps[1,i]=(.5*w+.5*h).ravel()
        y[i]=mask(rgb,rows[img]).ravel()
    results=[]
    cases=[("HiCrop",[]),("HiFusion",list(range(len(images)))),("Router",srow["router_fusion_indices"]),
           ("Random draw 0",srow["random_assignment_indices"][0])]
    for j,(arm,chosen) in enumerate(cases):
        select=np.zeros(len(images),bool)
        select[chosen]=True
        scores=np.where(select[:,None],maps[1],maps[0])
        # Only positive thresholds contribute recall increments. Search their inclusive ranks
        # in the sorted negatives rather than sorting label/score pairs for every pixel.
        positives=scores[y]
        negatives=np.sort(scores[~y])
        thresholds,counts=np.unique(positives,return_counts=True)
        tp=counts[::-1].cumsum()[::-1]
        fp=len(negatives)-np.searchsorted(negatives,thresholds,side="left")
        exact=float(np.sum(counts/len(positives)*tp/(tp+fp)))
        err=abs(exact-srow["ap_high"][j])
        assert err<.001,(arm,exact,err)
        results.append({"arm":arm,"exact_ap":exact,"histogram_ap":srow["ap_high"][j],"absolute_difference":err})
    save(Path("exact_ap_audit.json"),{"status":"PASS","class":c,"seed":s,"k":k,"tested_pixels":y.size,
        "smoke_cell_sha256":sha(p),"script_sha256":sha(Path(__file__)),"max_abs_delta":max(x["absolute_difference"] for x in results),
        "checks":results})
    print("EXACT_POOLED_AP_PASS",flush=True)


if __name__=="__main__":
    main()
