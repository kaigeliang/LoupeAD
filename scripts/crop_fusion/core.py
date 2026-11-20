"""Frozen crop-fusion geometry and scoring; no learning or threshold selection."""
import cv2
import faiss
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA


def top1(x):
    v = np.asarray(x).reshape(-1)
    k = max(1, int(v.size * .01))
    return float(np.partition(v, v.size-k)[-k:].mean())


def boxes(hw):
    h, w = hw
    cw, ch = round(4*w/7), round(4*h/7)
    if min(cw, ch) < 1:
        raise ValueError('Image too small')
    return [(x,y,x+cw,y+ch) for x,y in [(0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch)]]


def rgb_prepare(rgb, resize):
    im = np.asarray(resize(Image.fromarray(rgb)))
    h,w = im.shape[:2]
    return im[:h-h%14,:w-w%14].astype(np.float64)/255


def low_detail(rgb, resize):
    im = resize(Image.fromarray(rgb))
    return np.asarray(im.resize((rgb.shape[1],rgb.shape[0]),Image.Resampling.BICUBIC)).copy()


def keep_mask(features, grid, enabled):
    if not enabled:
        return np.ones(grid,dtype=bool)
    np.random.seed(0)
    pc = PCA(n_components=1,svd_solver='randomized').fit_transform(features.astype(np.float32))
    mask = pc > 10
    gh,gw = grid
    middle = mask.reshape(grid)[int(gh*.2):int(gh*.8),int(gw*.2):int(gw*.8)]
    if middle.sum() <= middle.size*.35:
        mask = -pc > 10
    # Deliberately preserve official flattened Nx1 morphology.
    mask = cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return mask.astype(bool).reshape(grid)


def bank(features, gpu=False):
    f = np.concatenate(features).astype(np.float32)
    faiss.normalize_L2(f)
    idx = faiss.IndexFlatL2(f.shape[1])
    idx.add(f)
    return ExactGpuIndex(idx, f) if gpu else idx


def distances(index, features, grid, keep=None):
    if keep is None:
        keep = np.ones(grid,dtype=bool)
    q = features[keep.reshape(-1)].copy().astype(np.float32)
    output = np.zeros(grid,dtype=np.float64)
    if len(q):
        faiss.normalize_L2(q)
        d,_ = index.search(q,1)
        output[keep] = d[:,0]/2
    return output


def whole_map(d, hw):
    return cv2.resize(d,(hw[1],hw[0]),interpolation=cv2.INTER_LINEAR)


def local_map(crops, hw, keep):
    out = np.zeros(hw,dtype=np.float64)
    coverage = np.zeros(hw,dtype=np.uint8)
    for d,(x0,y0,x1,y1) in zip(crops,boxes(hw),strict=True):
        out[y0:y1,x0:x1] += cv2.resize(d,(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
        coverage[y0:y1,x0:x1] += 1
    if not coverage.all():
        raise ValueError('Crop coverage contains holes')
    out /= coverage
    out *= cv2.resize(keep.astype(np.uint8),(hw[1],hw[0]),interpolation=cv2.INTER_NEAREST)
    return out


def finish_maps(w,hi,lo):
    return {'AD_official':gaussian_filter(w,4),
            'CropFusion_K':gaussian_filter(.5*w+.5*hi,4),
            'HiCrop_only':gaussian_filter(hi,4),
            'LoFusion_K':gaussian_filter(.5*w+.5*lo,4)}


def template_map(query, references, hw):
    residuals=[];resized=[]
    for r in references:
        mismatch = r.shape != query.shape
        if mismatch:
            r = cv2.resize(r,(query.shape[1],query.shape[0]),interpolation=cv2.INTER_LINEAR)
        residuals.append(np.abs(r-query).mean(2));resized.append(mismatch)
    selected = int(np.argmin([r.mean() for r in residuals]))
    return gaussian_filter(whole_map(residuals[selected],hw),4), selected, resized


class ExactGpuIndex:
    """Full FP32 squared-L2 search on already FAISS-normalized features; no ANN."""
    def __init__(self, cpu, normalized):
        import torch
        self.cpu=cpu;self.ntotal=cpu.ntotal
        self.features=torch.from_numpy(normalized).to('cuda:0')
        self.norms=self.features.square().sum(1)

    def search(self, normalized_query, k):
        import torch
        assert k==1 and normalized_query.dtype==np.float32
        assert not torch.backends.cuda.matmul.allow_tf32
        ds=[];ids=[]
        with torch.inference_mode():
            for start in range(0,len(normalized_query),256):
                q=torch.from_numpy(normalized_query[start:start+256]).to('cuda:0')
                qnorm=q.square().sum(1)
                best=torch.full((len(q),),float('inf'),device=q.device)
                best_id=torch.zeros(len(q),dtype=torch.int64,device=q.device)
                for offset in range(0,self.ntotal,16384):
                    b=self.features[offset:offset+16384]
                    d=(qnorm[:,None]+self.norms[offset:offset+len(b)][None,:]-2*(q@b.T)).clamp_min_(0)
                    values,positions=d.min(1)
                    improve=values<best
                    best_id=torch.where(improve,positions+offset,best_id)
                    best=torch.minimum(best,values)
                ds.append(best.cpu().numpy());ids.append(best_id.cpu().numpy())
        return np.concatenate(ds)[:,None],np.concatenate(ids)[:,None]
