import os,sys,json
from pathlib import Path
import numpy as np, cv2,torch,faiss
from torch.nn import functional as F
os.environ['XFORMERS_DISABLED']='1';root=Path(__file__).resolve().parent.parent;base=Path(os.path.expanduser('~/projects/aiaa3201'));sys.path[:0]=[str(base/'scripts/p1'),str(base/'third_party/AnomalyDINO'),str(base/'third_party/dinov2')]
from run_diagnostic import load_frozen_model
from src.utils import augment_image
from src.post_eval import mean_top1p
m=json.loads((root/'course_runtime/course_manifest.json').read_text());cell=m['classes']['candle']['seeds']['0']['1'];rgb=(Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb'))).resolve();torch.set_num_threads(2);cv2.setNumThreads(1);faiss.omp_set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10);torch.backends.cuda.matmul.allow_tf32=False;model=load_frozen_model('cuda:0',{'smaller_edge':448})
a=cv2.cvtColor(cv2.imread(str(rgb/cell['references'][0])),cv2.COLOR_BGR2RGB);fs=[]
for im in augment_image(a):
 x,g=model.prepare_image(im);f=model.extract_features(x).astype(np.float32);faiss.normalize_L2(f);fs.append(f)
b=np.concatenate(fs);idx=faiss.IndexFlatL2(b.shape[1]);idx.add(b);im=cv2.cvtColor(cv2.imread(str(rgb/cell['calibration'][0])),cv2.COLOR_BGR2RGB);x,g=model.prepare_image(im);f=model.extract_features(x).astype(np.float32);np.random.seed(0);mask=model.compute_background_mask(f,g,threshold=10,masking_type=True);faiss.normalize_L2(f);d=idx.search(f,1)[0].ravel()/2
q=F.normalize(torch.from_numpy(f).cuda(),dim=1);bank=F.normalize(torch.from_numpy(b).cuda(),dim=1);t=torch.cat([(1-(chunk@bank.T).max(1).values).clamp_min(0) for chunk in q.split(256)]).cpu().numpy();error=float(np.max(abs(t-d)));assert error<2e-5;score=mean_top1p(np.where(mask,d,0));assert np.isfinite(score);print('AD_NORMAL_SMOKE_PASS',g,'parity_max',error,'score_finite',np.isfinite(score),'peak_gpu_bytes',torch.cuda.max_memory_allocated(),flush=True)
