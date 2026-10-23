"""Versioned baseline models: numerical definitions preserved from course/models.py."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import functional as TF
from .common import ROOT, DATA, read, sha


def verify_sources():
    for name, source in read(ROOT/'research/course/source_snapshots.json').items():
        for path, expected in source['files'].items():
            assert sha(ROOT/'third_party'/name/path)==expected,(name,path)


def rgb(image, size=448, native=False):
    image=Image.open(DATA/image).convert('RGB')
    return np.asarray(image.resize((size,size),Image.Resampling.BILINEAR if not native else Image.Resampling.BICUBIC)).copy()


def top_score(m):
    flat=np.asarray(m).reshape(-1); n=max(1,int(len(flat)*.01))
    return float(np.partition(flat,len(flat)-n)[-n:].mean())


def load_dino():
    sys.path[:0]=[str(ROOT/'third_party/dinov2'),str(ROOT/'third_party/AnomalyDINO'),str(ROOT/'scripts/p1')]
    from run_diagnostic import load_frozen_model
    assert sha(ROOT/'weights/dinov2_vits14_pretrain.pth')=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    return load_frozen_model('cuda:0',{'smaller_edge':448})


def load_ac():
    sys.path.insert(0,str(ROOT/'third_party/AnomalyCLIP'))
    from AnomalyCLIP_lib.build_model import build_model
    from prompt_ensemble import AnomalyCLIP_PromptLearner
    assert sha(ROOT/'weights/ViT-L-14-336px.pt')=='3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
    checkpoint=ROOT/'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth'
    assert sha(checkpoint)=='415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4'
    archive=torch.jit.load(str(ROOT/'weights/ViT-L-14-336px.pt'),map_location='cpu')
    state=dict(archive.state_dict());del archive
    details=dict(Prompt_length=12,learnabel_text_embedding_depth=9,learnabel_text_embedding_length=4)
    model=build_model('ViT-L/14@336px',state,details).float().eval().requires_grad_(False)
    del state
    prompt=AnomalyCLIP_PromptLearner(model,details)
    prompt.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['prompt_learner'],strict=True)
    prompt.eval().requires_grad_(False)
    model.visual.DAPM_replace(DPAM_layer=20)
    return model.eval().requires_grad_(False).to('cuda'),prompt.to('cuda')


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),nn.Conv2d(128,8,1))
        self.decoder=nn.Sequential(nn.Conv2d(8,128,1),nn.ReLU(),nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,3,4,2,1),nn.Sigmoid())
    def forward(self,x):return self.decoder(self.encoder(x))


def align_template(reference, query):
    """Warp normal reference INTO query coordinates; anomaly map stays in query frame."""
    import cv2
    warp=np.eye(2,3,dtype=np.float32);rho=None;failure=None
    try:
        ref_gray=cv2.cvtColor(cv2.resize(reference,(224,224)),cv2.COLOR_RGB2GRAY)
        query_gray=cv2.cvtColor(cv2.resize(query,(224,224)),cv2.COLOR_RGB2GRAY)
        rho,warp=cv2.findTransformECC(query_gray,ref_gray,warp,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-5),None,5)
        if np.linalg.norm(warp[:,2])>224*.25:raise ValueError('ECC translation exceeds fixed sanity bound')
        warp[:,2]*=2
        aligned=cv2.warpAffine(reference,warp,(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
    except (cv2.error,ValueError) as err:
        failure=str(err).split('\n')[0];aligned=reference
    return aligned,rho,warp,failure
