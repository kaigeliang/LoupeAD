"""Deterministic PCA rank selection when the GPU backend lacks deterministic prefix sums."""
import argparse
from pathlib import Path
import torch
import score_budget as study

base_identity=study.identity


def identity(ds,rule,manifest):
    stamp=base_identity(ds,rule,manifest)
    stamp["pca_rank_implementation"]=study.digest(Path(__file__))
    return stamp


def fit(bank,rule):
    assert rule=="pca"
    x=bank.double()
    mu=x.mean(0)
    x-=mu
    eig,basis=torch.linalg.eigh(x.T@x)
    eig_cpu=eig.flip(0).clamp_min(0).cpu()
    count=int(torch.searchsorted(eig_cpu.cumsum(0), .99*eig_cpu.sum()).item())+1
    return mu.float(),basis[:, -count:].float()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("rule",choices=["pca"])
    args=p.parse_args()
    study.fit=fit
    study.identity=identity
    with torch.inference_mode():
        study.produce(args.dataset,args.rule,False,"cuda")
