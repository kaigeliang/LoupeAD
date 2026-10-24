"""Fit-derived v2; v1 geometry and NO_GO receipt remain unchanged."""
from scripts.moving_crop.geometry import *
# Ceil of FIT-only maximal product-envelope half-extent + known stress bound
# +14px safe edge+2px rounding allowance minus128px tile half-width.
OFFSETS=(61,29)
def boxes(center,wh):
    w,h=wh;cx,cy=center;cw,ch=round(256*w/448),round(256*h/448);out=[]
    for dy in (-OFFSETS[1],OFFSETS[1]):
        for dx in (-OFFSETS[0],OFFSETS[0]):
            x=round((cx+dx)*w/448-cw/2);y=round((cy+dy)*h/448-ch/2)
            out.append((x,y,x+cw,y+ch))
    if any(x<0 or y<0 or x1>w or y1>h for x,y,x1,y1 in out):return None
    return out
