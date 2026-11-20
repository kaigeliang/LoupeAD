"""SPACE paper reimplementation; all unresolved choices live in protocol.json.

PDN/AE builders are loaded from pinned nelson1425/EfficientAD common.py
(Apache-2.0, unofficial). No claim of author-code parity is made.
"""
import copy
import torch
from torch import nn


def selected_mean(error, mask):
    """Algorithm A selected mean; empty selections give differentiable zero."""
    return (error * mask).sum() / mask.sum().clamp_min(1)


def structural_loss(t, so, sw, ss, criterion, active):
    fo = (t - so).square()
    # Algorithm A leaves the first criterion undefined: bootstrap with all KD.
    mo = torch.ones_like(fo, dtype=torch.bool) if criterion is None else fo.detach() > criterion
    kd = selected_mean(fo, mo)
    if not active:
        return kd, {"kd": kd.detach(), "scl": kd.detach()*0, "clean_gate": mo.float().mean()}, fo.detach()
    mw = (t - sw.detach()).square() < criterion
    ms = (t - ss.detach()).square() < criterion
    # Equation 5, not the conflicting D_os subscript in Algorithm A line 24.
    scl = (selected_mean((so.detach()-sw).square(), mw)
           + selected_mean((so.detach()-ss).square(), ms)
           + selected_mean((sw-ss).square(), mw & ms))
    return kd+scl, {"kd": kd.detach(), "scl": scl.detach(), "clean_gate": mo.float().mean(),
                    "weak_gate": mw.float().mean(), "strong_gate": ms.float().mean()}, fo.detach()


def acquisition_loss(kind, t0, s0, tv, sv, criterion):
    # Identical ORIGINAL cross-view gate in B/C/D; no new same-view gate.
    gate = (t0 - sv.detach()).square() < criterion
    if kind == "same_aug":
        error = (sv - s0.detach()).square()
    elif kind == "aug_kd":
        error = (tv - sv).square()
    elif kind == "rtc":
        error = ((tv-sv) - (t0-s0).detach()).square()
    else:
        raise ValueError(kind)
    return selected_mean(error, gate), gate.float().mean()


class Converter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(384,384,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(384,384,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(384,384,3,padding=1))
    def forward(self, x):
        return x + self.layers(x)


class Space(nn.Module):
    def __init__(self, common, teacher_path):
        super().__init__()
        self.teacher = common.get_pdn_medium(384)
        self.teacher.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
        self.teacher.requires_grad_(False).eval()
        self.student = common.get_pdn_medium(384)
        self.student_ema = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.ae = common.get_autoencoder(384)
        assert self.ae[10].in_channels == self.ae[10].out_channels == 64
        self.ae[10] = nn.Conv2d(64,256,8)
        self.ae[12] = nn.Conv2d(256,64,4,padding=2)
        self.fm = Converter()
        self.register_buffer("teacher_mean", torch.zeros(1,384,1,1))
        self.register_buffer("teacher_std", torch.ones(1,384,1,1))

    @torch.no_grad()
    def t(self, x):
        return (self.teacher(x) - self.teacher_mean) / self.teacher_std

    @torch.no_grad()
    def update_student_ema(self, alpha=.999):
        for dst, src in zip(self.student_ema.parameters(), self.student.parameters()):
            dst.mul_(alpha).add_(src, alpha=1-alpha)

    def logical_loss(self, x):
        target = self.t(x)
        # Choice: smoothed student is the FM input, and deployed in both branches.
        with torch.no_grad():
            s = self.student_ema(x)
        ae = self.ae(x)
        error = (ae-self.fm(s.detach())).square()
        hard = error.detach() >= torch.quantile(error.detach(), .99)
        return (ae-target).square().mean() + .1*selected_mean(error, hard)

    @torch.no_grad()
    def maps(self, x):
        return self.details(x)[0]

    @torch.no_grad()
    def details(self, x):
        s = self.student_ema(x)
        t = self.t(x)
        return torch.cat(((t-s).square().mean(1,keepdim=True),
                          (self.ae(x)-self.fm(s)).square().mean(1,keepdim=True)),1), t, s
