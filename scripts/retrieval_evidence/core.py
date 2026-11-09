"""Trainable evidence heads over detached, already-retrieved deep features."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('full', 'no_pair', 'query_only', 'retrieved_reference_only',
        'distance_only', 'residual_only_nonlinear', 'signed_linear', 'shuffled_reference')


@dataclass
class Evidence:
    query: torch.Tensor                 # [B,9,384], normalized final features
    query_valid: torch.Tensor           # [B,9], canvas validity, not query keep
    reference: torch.Tensor             # [B,4,4,9,384]
    reference_valid: torch.Tensor       # [B,4,4,9]
    distances: torch.Tensor             # [B,4,4], original half-squared L2
    base: torch.Tensor                  # [B], original full-bank 1NN distance
    shuffled: bool = False              # set by whole-image, per-source permutation

    def detached(self, device=None):
        return Evidence(**{k: v.detach().to(device=device) for k, v in vars(self).items()
                           if k != 'shuffled'},shuffled=self.shuffled)

    def take(self, indices):
        return Evidence(**{k: v[indices] for k, v in vars(self).items() if k != 'shuffled'},
                        shuffled=self.shuffled)

    def validate(self):
        b = len(self.base)
        expected = dict(query=(b,9,384), query_valid=(b,9),
                        reference=(b,4,4,9,384), reference_valid=(b,4,4,9),
                        distances=(b,4,4), base=(b,))
        for k, shape in expected.items():
            v = getattr(self,k)
            if tuple(v.shape) != shape or not bool(torch.isfinite(v).all()):
                raise ValueError(f'Invalid evidence {k}: {tuple(v.shape)}')
        if self.query_valid.dtype != torch.bool or self.reference_valid.dtype != torch.bool:
            raise ValueError('Validity masks must be boolean')
        if not bool(self.query_valid[:,4].all() and self.reference_valid[:,:,:,4].all()):
            raise ValueError('Retrieved centers must be in canvas')
        if bool((self.distances < -2e-5).any() or (self.base < -2e-5).any()):
            raise ValueError('Invalid negative squared distance')


class SourceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(96,eps=1e-5)
        self.attention = nn.MultiheadAttention(96,3,dropout=0,batch_first=True)
        self.ffnorm = nn.LayerNorm(96,eps=1e-5)
        self.ff = nn.Sequential(nn.Linear(96,192),nn.GELU(),nn.Linear(192,96))
        self.output = nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, source):
        a = self.norm(source)
        x = source + self.attention(a,a,a,need_weights=False)[0]
        x = x + self.ff(self.ffnorm(x))
        return self.output(torch.cat((x.mean(1),x.amax(1)),dim=-1)).squeeze(-1)


class EvidenceHead(nn.Module):
    """One frozen arm definition. No absolute coordinates or source identifiers."""
    def __init__(self, arm='full'):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Unknown arm: {arm}')
        self.arm = arm
        if arm == 'signed_linear':
            self.linear = nn.Linear(384,1)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            return
        self.decoder = SourceDecoder()
        if arm == 'residual_only_nonlinear':
            self.residual = nn.Sequential(nn.Linear(384,96),nn.GELU(),nn.Linear(96,96))
            return
        self.projection = nn.Linear(384,96)
        self.relative = nn.Parameter(torch.zeros(9,96))
        self.qnorm = nn.LayerNorm(96,eps=1e-5)
        self.rnorm = nn.LayerNorm(96,eps=1e-5)
        self.attention = nn.MultiheadAttention(96,3,dropout=0,batch_first=True)
        self.ffnorm = nn.LayerNorm(96,eps=1e-5)
        self.ff = nn.Sequential(nn.Linear(96,192),nn.GELU(),nn.Linear(192,96))
        self.relation = nn.Sequential(nn.Linear(289,96),nn.GELU(),nn.Linear(96,96))

    def forward(self, evidence):
        # Input detachment is enforced here as well as in retrieval, not left to caller.
        e = evidence.detached()
        e.validate()
        if e.shuffled != (self.arm == 'shuffled_reference'):
            raise ValueError('Arm/reference permutation provenance mismatch')
        delta = e.query[:,None,None,4,:] - e.reference[:,:,:,4,:]
        if self.arm == 'signed_linear':
            return self.linear(delta).squeeze(-1).mean((1,2))
        if self.arm == 'residual_only_nonlinear':
            return self.decoder(self.residual(delta).mean(2))
        if self.arm == 'query_only':
            # Fixed valid fixture also erases reference-boundary metadata leakage.
            e = replace(e,reference=torch.zeros_like(e.reference),
                        reference_valid=torch.ones_like(e.reference_valid),
                        distances=torch.zeros_like(e.distances))
        elif self.arm == 'retrieved_reference_only':
            e = replace(e,query=torch.zeros_like(e.query),
                        query_valid=torch.ones_like(e.query_valid),
                        distances=torch.zeros_like(e.distances))
        elif self.arm == 'distance_only':
            e = replace(e,query=torch.zeros_like(e.query), reference=torch.zeros_like(e.reference),
                        query_valid=torch.ones_like(e.query_valid),
                        reference_valid=torch.ones_like(e.reference_valid))
        b = len(e.base)
        q = self.projection(e.query)
        r = self.projection(e.reference)
        q9 = (q+self.relative)[:,None,None].expand(-1,4,4,-1,-1).reshape(-1,9,96)
        r9 = (r+self.relative).reshape(-1,9,96)
        a = self.attention(self.qnorm(q9),self.rnorm(r9),self.rnorm(r9),
                           key_padding_mask=~e.reference_valid.reshape(-1,9),
                           need_weights=False)[0]
        t = q9-a
        h = t+self.ff(self.ffnorm(t))
        valid = e.query_valid[:,None,None].expand(-1,4,4,-1).reshape(-1,9,1)
        # All eight noncentral query neighbors have an actual path to the output.
        pooled = (h*valid).sum(1)/valid.sum(1)
        if self.arm == 'distance_only':
            # Explicit seventeenth scalar: original full-bank d0, not an assumed
            # numerically exact reconstruction from source-top4 distances.
            pooled = torch.cat((torch.log(e.base.clamp_min(0)+1e-8).to(pooled.dtype)[:,None,None]
                                .expand(-1,16,1).reshape(-1,1),
                                torch.zeros_like(pooled[:,1:])),dim=-1)
        signed = q[:,None,None,4,:]-r[:,:,:,4,:]
        product = q[:,None,None,4,:]*r[:,:,:,4,:]
        if self.arm in ('retrieved_reference_only','distance_only'):
            signed = torch.zeros_like(signed)
            product = torch.zeros_like(product)
        # Clamp roundoff only in auxiliary log input; original base is never changed.
        logd = torch.log(e.distances.clamp_min(0)+1e-8)[...,None]
        if self.arm in ('query_only','retrieved_reference_only'):
            logd = torch.zeros_like(logd)
        pair = self.relation(torch.cat((pooled.reshape(b,4,4,96),signed,product,logd),-1))
        return self.decoder(pair.mean(2))


def corrected_grid(base, logits, keep):
    """Identity-preserving correction; base precision and original zeros retained."""
    if base.shape != logits.shape or base.shape != keep.shape:
        raise ValueError('Correction geometry mismatch')
    if not bool(torch.isfinite(base).all() and torch.isfinite(logits).all()):
        raise ValueError('Nonfinite correction')
    return torch.where(keep,base*torch.exp(torch.tanh(logits).to(base.dtype)),torch.zeros_like(base))


def paired_loss(za,zb,labels,arm='full'):
    if za.shape != zb.shape or za.shape != labels.shape or not len(labels):
        raise ValueError('Invalid paired supervision')
    parts = []
    for value in (0,1):
        use = labels == value
        if bool(use.any()):
            parts.append((F.binary_cross_entropy_with_logits(za[use],labels[use])+
                          F.binary_cross_entropy_with_logits(zb[use],labels[use]))*.5)
    if not parts or not bool(((labels==0)|(labels==1)).all()):
        raise ValueError('Invalid proxy labels')
    bce = torch.stack(parts).mean()
    pair = ((za.sigmoid()-zb.sigmoid())**2).mean()
    penalty = (za.tanh().square().mean()+zb.tanh().square().mean())*.5
    total = bce+(0 if arm=='no_pair' else .1)*pair+.001*penalty
    return total,dict(bce=bce,pair=pair,penalty=penalty)
