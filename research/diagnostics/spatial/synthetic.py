"""Array-only end-to-end fixture. Fictitious scores, never a detection result."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .geometry import Geometry
from .stages import StageBundle
from .evaluation import Annotation, fit_thresholds, evaluate_group
from .baselines import fit_normal_scale


def fixture(model='anomalydino'):
    rng=np.random.default_rng(17)
    geometry=Geometry((12,16),(12,16),(0,0,12,16),(3,4),(12,16),'original')
    fit=[];threshold=[];query=[];anns={}
    for role,n,target in [('calibration_fit',16,fit),('calibration_threshold',16,threshold),('development_query',4,query)]:
        for i in range(n):
            identity=f'synthetic/{model}/{role}/{i}'
            u=rng.normal(0,.1,(12,16));mask=np.zeros((12,16),bool)
            if role=='development_query' and i>=2:
                mask[5,7]=True;u[5,7]=3
            maps=dict(native=u.reshape(3,4,4,4).mean((1,3)),prepost=u,post=gaussian_filter(u,4))
            if model=='anomalydino':maps['native_pre_mask']=maps['native'].copy()
            record=StageBundle(model,identity,'synthetic',role,geometry,.75 if mask.any() else .25,maps,
                               dict(data_origin='SYNTHETIC_ARRAYS_ONLY',official_image_route='synthetic fixed independent scalar'))
            target.append(record)
            if role=='development_query':anns[identity]=Annotation(identity,mask,int(mask.any()))
    return fit,threshold,query,anns


def run_fixture(model='anomalydino'):
    fit,threshold,query,anns=fixture(model)
    scale=fit_normal_scale(fit);thresholds=fit_thresholds(threshold,scale)
    return fit+threshold+query,evaluate_group(query,anns,scale,thresholds)
