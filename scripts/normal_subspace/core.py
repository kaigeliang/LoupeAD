"""Controlled PCA residual on the same cached unit-normalized DINO features."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import sys,gzip,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scripts.p3_diagnosis.common import ROOT,read,save,sha,key,csvwrite
from research.course.p3_af import top,render,scale50,combine_grids,seed_for
OUT=ROOT/'research/outputs/course_p3_subspace_v1'
AF=ROOT/'research/outputs/course_p3_af_v1'
CROP=ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'
ARMS=('PCA99','PCA_NN','Random_NN','AD_P','Amulti')
def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def check():
    p=read(OUT/'plan.json')
    for k in ['source_sha256','input_sha256']:
        for n,h in p[k].items():assert sha(ROOT/n)==h,n
    return p
def fit_pca(bank):
    x=np.asarray(bank,np.float64);mu=x.mean(0);c=x-mu
    eig,v=np.linalg.eigh(c.T@c/(len(x)-1));order=np.argsort(eig)[::-1];eig=np.maximum(eig[order],0);v=v[:,order]
    rank=int(np.searchsorted(np.cumsum(eig)/eig.sum(),.99)+1);assert 0<rank<x.shape[1]
    return mu,v[:,rank:],rank,eig

def residual(q,mu,complement):
    return np.linalg.norm((np.asarray(q,np.float64)-mu)@complement,axis=1)

def readout(values,p):
    return np.maximum((values[:,0]-p['top']['median'])/p['top']['scale'],(values[:,1]-p['max']['median'])/p['max']['scale'])
