"""Object-centred, inward crop grid with explicit rejection and canvas mapping.

The locator is the pinned server-v2 normal-only algorithm. It locates crop
coordinates only; its binary mask never deletes anomaly responses.
"""
from pathlib import Path
import ast
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,label,binary_fill_holes
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'scripts/crop_boundary_server_v2/study_b2.py'
# Import only pure definitions, avoiding that CPU CLI's CUDA environment mutation.
_tree=ast.parse(SOURCE.read_text())
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name in ('locate','rejection','require')],type_ignores=[]),str(SOURCE),'exec'))
ARMS=('original_absolute_contrast','normalized_contrast','fit_occupancy_quantile')
PARAMS=__import__('json').loads((ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b2_results/parameters.json').read_text())

def locate_center(rgb):
    z=locate(rgb,PARAMS['frozen_occupancy'])
    reasons=rejection(z,PARAMS['candidate'],ARMS[2])
    return z['center'],reasons

def boxes(center,wh):
    """Four 256/448 tiles; x offsets +/-32/448, y +/-16/448; 320x288/448 union. No clamp/pad."""
    w,h=wh;cx,cy=center
    cw,ch=round(256*w/448),round(256*h/448)
    out=[]
    for dy in (-16,16):
        for dx in (-32,32):
            x=round((cx+dx)*w/448-cw/2);y=round((cy+dy)*h/448-ch/2)
            out.append((x,y,x+cw,y+ch))
    if any(x<0 or y<0 or x1>w or y1>h for x,y,x1,y1 in out):return None
    return out

def canvas_boxes(source_boxes,wh):
    w,h=wh
    return [tuple(round(v*448/(w if i%2==0 else h)) for i,v in enumerate(b)) for b in source_boxes]

def safe_support(source_boxes,wh):
    mask=np.zeros((448,448),bool)
    if source_boxes is not None:
        for x,y,x1,y1 in canvas_boxes(source_boxes,wh): mask[y+14:y1-14,x+14:x1-14]=True
    return mask

def views(rgb,source_boxes):
    im=Image.fromarray(rgb);wh=im.size
    low=im.resize((448,448),Image.Resampling.BILINEAR).resize(wh,Image.Resampling.BILINEAR)
    return [np.asarray(x.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for x in (im,low) for b in source_boxes]

def stitch(grids,source_boxes,wh):
    import cv2
    out=np.zeros((448,448),np.float32);count=np.zeros_like(out)
    for grid,(x,y,x1,y1) in zip(grids,canvas_boxes(source_boxes,wh)):
        tile=cv2.resize(np.asarray(grid,np.float32),(x1-x,y1-y),interpolation=cv2.INTER_LINEAR)
        out[y+14:y1-14,x+14:x1-14]+=tile[14:-14,14:-14]
        count[y+14:y1-14,x+14:x1-14]+=1
    support=count>0
    out/=np.maximum(count,1)
    # Normalized convolution avoids artificially suppressing the safe-support edge.
    num=gaussian_filter(out,4);den=gaussian_filter(support.astype(np.float32),4)
    out=np.divide(num,den,out=np.zeros_like(out),where=den>1e-8)
    return out,support

def fuse(whole,crop,support,whole_iqr,crop_iqr):
    w=whole.astype(np.float64)/whole_iqr
    return np.where(support,.5*w+.5*crop/crop_iqr,w)
