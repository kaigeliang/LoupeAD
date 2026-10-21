"""Real CUDA sample checks on normal calibration data before full scoring."""
from pathlib import Path
import argparse,os,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ['XFORMERS_DISABLED']='1'
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import DATA,RUN,PROTOCOL,MANIFEST,protocol,save,sha
from research.course.models import load_dino,load_ac,ConvAE,verify_sources,rgb
ap=argparse.ArgumentParser();ap.add_argument('model',choices=['dino','ac']);args=ap.parse_args()
torch.set_num_threads(4);torch.manual_seed(17);torch.backends.cuda.matmul.allow_tf32=False
p,m=protocol();verify_sources();image=m['classes']['candle']['calibration'][0]
start=time.monotonic();receipt=dict(model=args.model,image=image,protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
with torch.inference_mode():
    if args.model=='dino':
        import faiss
        faiss.omp_set_num_threads(4)
        wrapper=load_dino();a=rgb(image);x=TF.normalize(TF.to_tensor(a),(.485,.456,.406),(.229,.224,.225));f=wrapper.extract_features(x);assert f.shape==(1024,384) and np.isfinite(f).all()
        a2=rgb(m['classes']['candle']['calibration'][1]);g=wrapper.extract_features(TF.normalize(TF.to_tensor(a2),(.485,.456,.406),(.229,.224,.225)))
        q=F.normalize(torch.from_numpy(f),dim=1);b=F.normalize(torch.from_numpy(g),dim=1);expected=(1-(q.cuda()@b.cuda().T).max(1).values).cpu().numpy()
        index=faiss.IndexFlatL2(384);index.add(b.numpy());d,_=index.search(q.numpy(),1);error=float(np.abs(d[:,0]/2-expected).max());assert error<2e-5
        receipt.update(features_shape=list(f.shape),faiss_vs_torch_max_abs=error)
    else:
        model,prompt=load_ac();prompts,tokenized,compound=prompt(cls_id=None);text=model.encode_text_learn(prompts,tokenized,compound).float();text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        image_tensor=TF.normalize(TF.to_tensor(rgb(image,518,native=True)),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
        global_features,patches=model.encode_image(image_tensor,[24],DPAM_layer=20)
        score=((F.normalize(global_features,dim=-1)@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]
        assert 0<=float(score)<=1 and all(torch.isfinite(x).all() for x in patches)
        receipt.update(global_shape=list(global_features.shape),patch_shapes=[list(x.shape) for x in patches],text_shape=list(text.shape),normal_image_score=float(score))
receipt.update(status='PASS',elapsed_seconds=time.monotonic()-start)
save(RUN/f'smoke_{args.model}.json',receipt);print(receipt,flush=True)
