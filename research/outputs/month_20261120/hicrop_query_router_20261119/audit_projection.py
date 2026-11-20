"""Independent dense overlap oracle, using normal calibration maps only."""
from pathlib import Path

import cv2
import numpy as np

from replay import projection, key, setup, save, sha


def main():
    rows=[]
    for mode,c in (("visa","candle"),("mvtec","bottle")):
        manifest,_,source,_,core,_,h=setup(mode)
        ids=manifest["classes"][c]["seeds"]["0"]["4"]["calibration"][:3]
        for image in ids:
            path=source/c/key(image)
            with np.load(path,allow_pickle=False) as raw:
                grid=raw["H"][0,manifest["shots"].index(4)]
                keep,shape=raw["keep"],raw["wh"].tolist()
            fg=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).astype(bool)
            boxes=core.canvas_boxes(*shape)
            stack=np.full((4,448,448),np.nan,dtype=np.float32)
            for j,(x,y,xx,yy) in enumerate(boxes):
                stack[j,y:yy,x:xx]=cv2.resize(grid[j],(xx-x,yy-y),interpolation=cv2.INTER_LINEAR)
            pick=(np.isfinite(stack).sum(axis=0)>1)&fg
            assert pick.any()
            selected=stack[:,pick]
            candidate=np.sort(np.nanmax(selected,axis=0)-np.nanmin(selected,axis=0))
            z=.95*(len(candidate)-1)
            i=int(z)
            expected=float(candidate[i])+(z-i)*float(candidate[min(i+1,len(candidate)-1)]-candidate[i])
            m,actual,e=projection(grid,boxes,fg)
            assert not e and abs(expected-actual)<1e-12
            np.testing.assert_array_equal(m,core.stitch(grid,shape,keep))
            noloc,zero,empty=projection(grid,boxes,fg&False)
            assert empty and zero==0. and not noloc.any()
            rows.append({"dataset":mode,"class":c,"input_sha256":sha(path),"overlap_foreground_pixels":int(pick.sum()),
                         "q95_max_minus_min_direct":expected,"q95_replay":actual,"empty_policy":"PASS"})
    save(Path("projection_audit.json"),{"status":"PASS","queries":rows,"script_sha256":sha(Path(__file__))})
    print("PROJECTION_AUDIT_PASS",len(rows),flush=True)


if __name__=="__main__":
    main()
