"""One fixed upper-direction joint normal-neighborhood readout."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
B=ROOT/'research/outputs/course_p3_joint_calibration_v1'
def distance(x,bank,exclude=None):
 x=np.atleast_2d(np.asarray(x,float));bank=np.asarray(bank,float)
 d=np.sqrt((np.maximum(x[:,None,:]-bank[None,:,:],0)**2).sum(2))
 if exclude is not None:d[np.arange(len(x)),exclude]=np.inf
 return np.sort(d,axis=1)[:,:5].mean(1)
def vector(g,l,ep):
 return [(g-ep['fit']['global']['median'])/ep['fit']['global']['scale'],(l-ep['fit']['local']['median'])/ep['fit']['local']['scale']]
def predict(v,model):return float((distance(v,model['bank'])[0]-model['median'])/model['rms'])
def freeze_check():
 p=read(B/'plan.json')
 for n,h in p['sha256'].items():assert sha(ROOT/n)==h,n
 return p
