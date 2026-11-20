"""Normalized local-increment adapter and paired proxy operations."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN_ARMS = ('ordinary', 'protected', 'shuffled', 'synthetic')
CONDITIONS = ('clean','dim','bright','rotate_plus','rotate_minus','blur','combined')
ARMS = ('official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean') + tuple(
    a+'_'+r for a in TRAIN_ARMS for r in ('top','max'))


class Adapter(nn.Module):
    def __init__(self, dim=384, rank=8):
        super().__init__()
        self.down = nn.Linear(dim,rank,bias=False)
        self.up = nn.Linear(rank,dim,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return F.normalize(x+self.up(F.gelu(self.down(x))),dim=-1)


def nearest(q, bank, chunk=256):
    """Squared Euclidean / 2; differentiable in both adapted arguments."""
    norm = (bank*bank).sum(-1)
    return torch.cat([(((x*x).sum(-1)[:,None]+norm[None]-2*x@bank.T)*.5)
                     .clamp_min(0).min(-1).values for x in q.split(chunk)])


def losses(adapter, data, bank, region, center, target=None, classifier=None):
    # data four [N,D] arrays: x, E(x), inverse(T(x)), inverse(T(E(x))).
    x,e,t,te = data
    gx,ge,gt,gte = [adapter(z) for z in data]
    inv = ((gt-gx)**2).sum(-1).mean()
    anchor = torch.stack([((a-b)**2).sum(-1).mean() for a,b in zip((gx,ge,gt,gte),data)]).mean()
    dist = nearest(torch.cat((gx,gt)),adapter(bank))
    tail = dist.topk(max(1,int(len(dist)*.01))).values.mean()
    if target is None: target=(e-x).detach()
    preserve=((gte-gt-target)**2).sum(-1)[region].mean()
    classification = x.new_zeros(())
    if classifier is not None:
        # All selected positions are within edited support; balanced x/e and T pairs.
        logits=classifier(torch.cat((gx[center],gt[center],ge[center],gte[center]))).flatten()
        labels=torch.cat((torch.zeros(2*int(center.sum()),device=x.device),torch.ones(2*int(center.sum()),device=x.device)))
        classification=F.binary_cross_entropy_with_logits(logits,labels)
    return dict(inv=inv,anchor=anchor,tail=tail,preserve=preserve,classification=classification)


def edit(rgb, kind, rng):
    """Normal-only edits; 3x3 patch footprint plus a one-patch loss ring."""
    import cv2
    h,w=rgb.shape[:2];gh,gw=h//14,w//14
    y=int(rng.integers(2,gh-5));x=int(rng.integers(2,gw-5))
    yy,xx=y*14,x*14;out=rgb.copy();size=42
    if kind=='copy':
        sy=(y+gh//2)%(gh-3);sx=(x+gw//2)%(gw-3)
        out[yy:yy+size,xx:xx+size]=rgb[sy*14:sy*14+size,sx*14:sx*14+size]
    elif kind=='line':
        color=rgb[yy:yy+size,xx:xx+size].mean((0,1))
        color=np.clip(color+(0.25 if rng.integers(2) else -0.25),0,1)
        cv2.line(out,(xx+5,yy+7),(xx+35,yy+33),color.tolist(),3,cv2.LINE_8)
    elif kind=='smooth':
        dy,dx=np.mgrid[-1:1:complex(size),-1:1:complex(size)]
        alpha=np.exp(-4*(dx*dx+dy*dy)).astype(np.float32)[...,None]
        out[yy:yy+size,xx:xx+size]=np.clip(out[yy:yy+size,xx:xx+size]+alpha*.2,0,1)
    elif kind!='sham': raise ValueError(kind)
    region=np.zeros((gh,gw),bool);region[y-1:y+4,x-1:x+4]=True
    center=np.zeros((gh,gw),bool);center[y:y+3,x:x+3]=True
    return out,region.ravel(),center.ravel(),dict(kind=kind,y=y,x=x,size=size)


def inverse_grid(z,hw,k):
    shape=hw if k%2==0 else hw[::-1]
    return np.ascontiguousarray(np.rot90(z.reshape(*shape,-1),-k,axes=(0,1)).reshape(-1,z.shape[-1]))


def top1(z):
    return float(np.sort(np.asarray(z,np.float64).ravel())[-max(1,int(z.size*.01)):].mean())


def selftest():
    torch.manual_seed(5)
    x=F.normalize(torch.randn(12,16),dim=-1);m=Adapter(16,4)
    assert torch.allclose(m(x),x,atol=2e-7)
    target=F.normalize(x+.1*torch.randn_like(x),dim=-1)
    ((m(x)-target)**2).sum().backward()
    assert m.up.weight.grad.abs().sum()>0 and m.down.weight.grad.abs().sum()==0
    b=F.normalize(torch.randn(17,16),dim=-1)
    expected=((x.double()[:,None]-b.double()[None])**2).sum(-1).min(-1).values*.5
    assert torch.allclose(nearest(x,b,3).double(),expected,atol=3e-7)
    z=np.arange(3*5*4).reshape(3,5,4)
    for k in range(4): assert np.array_equal(inverse_grid(np.rot90(z,k).reshape(-1,4),(3,5),k),z.reshape(-1,4))
    rgb=np.random.default_rng(2).random((140,196,3),dtype=np.float32)
    for kind in ('copy','line','smooth','sham'):
        out,ring,center,desc=edit(rgb,kind,np.random.default_rng(10))
        delta=np.any(out!=rgb,axis=-1).reshape(10,14,14,14).any((1,3)).ravel()
        assert not (delta & ~center).any() and not (center & ~ring).any()
        if kind=='sham': assert np.array_equal(rgb,out)
    # Both representations are unit normalized: scale cannot reduce cosine distance.
    assert torch.allclose(F.normalize(x*3,dim=-1),x,atol=2e-7)
    assert top1(np.array([0.,1.]))==1.
    print('PASS: identity, initial gradient, full distance, non-square geometry, edit support, sham, unit norm, readout')


if __name__=='__main__': selftest()
