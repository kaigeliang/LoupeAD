"""D050 deterministic synthetic interventions and symmetric metric adaptation."""
import math
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.course.p3_af import seed_for

ARMS = ('M2', 'M3', 'M4', 'M5', 'M6', 'M7')
SIZES = (448, 672)

def transform(rgb, kind, value):
    a = rgb.astype(np.float64) / 255.
    if kind == 'gain': a *= value
    elif kind == 'gamma': a = a ** value
    else: raise ValueError(kind)
    return np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)

def make_edit(rgb, foreground, image, family, index, source_index=0):
    rng = np.random.default_rng(seed_for('dpm-v1', image, family, index))
    bin_id = (index + source_index) % 3
    bounds = ((.001, .005), (.005, .02), (.02, .05))[bin_id]
    fg = cv2.resize(foreground.astype(np.uint8), (448,448), interpolation=cv2.INTER_NEAREST)
    fg = cv2.erode(fg, np.ones((5,5), np.uint8)).astype(bool)
    for attempt in range(64):
        area = rng.uniform(*bounds) * 448**2
        aspect = rng.uniform(.67, 1.5)
        h = max(3, int(round(math.sqrt(area/aspect))))
        w = max(3, int(round(math.sqrt(area*aspect))))
        y = int(rng.integers(0,449-h)); x = int(rng.integers(0,449-w))
        if fg[y:y+h,x:x+w].mean() < .95: continue
        old = rgb[y:y+h,x:x+w].astype(float)
        if family == 'phase':
            # Real-image phase from a shifted patch, amplitude unchanged; fixed blend .5.
            shifted = np.roll(old, (max(1,h//4),max(1,w//4)), axis=(0,1))
            z = np.fft.fft2(old,axes=(0,1)); z2 = np.fft.fft2(shifted,axes=(0,1))
            replacement = np.fft.ifft2(np.abs(z)*np.exp(1j*np.angle(z2)),axes=(0,1)).real
            replacement = .5*old+.5*replacement
        elif family == 'color':
            direction = np.eye(3)[index%3] * (1 if index%2==0 else -1)
            replacement = old + 12*direction
        elif family == 'copy':
            sy = int(rng.integers(0,449-h)); sx = int(rng.integers(0,449-w))
            replacement = .5*old+.5*rgb[sy:sy+h,sx:sx+w].astype(float)
        else: raise ValueError(family)
        edited = rgb.copy()
        edited[y:y+h,x:x+w] = np.clip(np.rint(replacement),0,255).astype(np.uint8)
        mask = np.zeros((448,448),np.uint8); mask[y:y+h,x:x+w] = 1
        # An objective visibility test; no feature score or teacher-based selection.
        difference = abs(edited.astype(float)-rgb).mean(2)
        if not np.any(difference[mask.astype(bool)] >= 1): continue
        occupancy = cv2.resize(mask.astype(float),(48,48),interpolation=cv2.INTER_AREA)
        if not (occupancy >= .1).any(): continue
        sham = rgb.copy(); sham[y:y+h,x:x+w] = np.clip(np.rint(.5*old+.5*old),0,255).astype(np.uint8)
        assert np.array_equal(sham,rgb)
        return edited,mask,dict(bin=bin_id,xywh=[x,y,w,h],attempt=attempt,
            area_pixels=int(mask.sum()),MAE=float(difference[mask.astype(bool)].mean()),
            sham_byte_identical=True)
    return None,None,dict(bin=bin_id,excluded='no_valid_foreground_visible_edit',attempts=64)

class Metric(nn.Module):
    def __init__(self, dimension=384, rank=32, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.U = nn.Parameter(torch.randn(dimension,rank,generator=generator)*.02)
        self.V = nn.Parameter(torch.zeros(dimension,rank))
    def forward(self,x):
        return F.normalize(x+(x@self.V)@self.U.T,dim=-1)
    @torch.no_grad()
    def constrain(self):
        # QR gives exact nonzero singular values using a rank x rank matrix.
        _,ru = torch.linalg.qr(self.U,mode='reduced')
        _,rv = torch.linalg.qr(self.V,mode='reduced')
        largest = torch.linalg.svdvals(ru@rv.T)[0]
        if largest > .25: self.V.mul_(.25/largest)
        return float(largest)

def nearest(q,b,chunk=8192):
    """Exact argmin; selection detached, selected cosine retains exact gradient."""
    indices=[]
    with torch.no_grad():
        for block in q.detach().split(chunk): indices.append((block@b.detach().T).argmax(1))
    idx=torch.cat(indices)
    return (1-(q*b[idx]).sum(1)).clamp_min(0),idx

def combine(low,high,keep_low,keep_high,fit):
    # Tensor variant of frozen A: mask in native grid, bilinear, fixed scale, mean.
    n=low.shape[0]
    low=low.reshape(n,32,32)*keep_low
    high=high.reshape(n,48,48)*keep_high
    low=F.interpolate(low[:,None],(48,48),mode='bilinear',align_corners=False)[:,0]
    return ((low-fit[0][0])/fit[0][1]+(high-fit[1][0])/fit[1][1])/2

def readouts(maps,mask):
    image=maps.flatten(1).topk(23,dim=1).values.mean(1)
    mask=mask.to(maps.dtype)
    local=(maps*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    return torch.stack((local,image),dim=-1)

def objective(values,teacher,arm,iqr,q90,permutation):
    """values B x 4 x 2: x,Tx,Dx,TDx; each local/global readout."""
    v=values/iqr; t=teacher/iqr
    delta=v[:,2]-v[:,0]; transformed=v[:,3]-v[:,1]
    delta0=t[:,2]-t[:,0]; transformed0=t[:,3]-t[:,1]
    ranking=(F.relu(.5-delta).mean()+F.relu(.5-transformed).mean())/2
    # Sham views are byte identical, shared encoder and metric: zero exactly.
    invariant=(v[:,1]-v[:,0]).abs().mean()
    pair=(delta-transformed[permutation] if arm=='M6' else delta-transformed).abs().mean()
    preserve=(F.relu(torch.maximum(torch.full_like(delta,.5),.8*delta0)-delta).mean()+
              F.relu(torch.maximum(torch.full_like(transformed,.5),.8*transformed0)-transformed).mean())/2
    # Each batch consists of four independent sources, two same-area edits per source.
    # Collapse repeated normal sources BEFORE upper-tail aggregation.
    normal=v.reshape(4,2,4,2)[:,:,0:2,1].mean(1)
    tail=torch.stack([F.relu(normal[:,j]-q90[j]/iqr[1]).topk(1).values.mean() for j in range(2)]).mean()
    ordinary=(v[:,3]-v[:,2]).abs().mean()
    loss=ranking
    if arm in ('M3','M4','M5','M6','M7'):loss=loss+invariant
    if arm in ('M3','M5','M6','M7'):loss=loss+tail
    if arm in ('M4','M5','M6'):loss=loss+pair+preserve
    if arm=='M7':loss=loss+ordinary
    return loss,dict(ranking=ranking.detach(),invariance=invariant.detach(),pair=pair.detach(),
                     preserve=preserve.detach(),tail=tail.detach(),ordinary=ordinary.detach())
