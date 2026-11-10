"""Frozen tap contract; never constructs a model or reads data."""
import numpy as np

TAPS=(3,6,9,12)
INDICES=(2,5,8,11)

def extract_taps(model,batch,grid,*,authorized=False):
    """Future call only after explicit authorization; output remains pre-retrieval L2."""
    if authorized is not True:raise PermissionError('Encoder forward is not authorized')
    if tuple(getattr(batch,'shape',()))[:2]!=(1,3):raise ValueError('Expected one RGB tensor')
    if getattr(model,'num_register_tokens',None)!=0:raise ValueError('Unexpected register tokens')
    if getattr(model,'training',True) or getattr(model,'chunked_blocks',True) or len(getattr(model,'blocks',()))!=12 or getattr(model,'embed_dim',None)!=384:raise ValueError('Model not frozen ViT-S/14 eval')
    if any(p.requires_grad for p in model.parameters()):raise ValueError('Model parameters not frozen')
    if getattr(model,'patch_size',None)!=14:raise ValueError('Unexpected patch stride')
    if (batch.shape[-2]//14,batch.shape[-1]//14)!=tuple(grid) or batch.shape[-2]%14 or batch.shape[-1]%14:raise ValueError('Input/grid mismatch')
    import torch
    with torch.inference_mode():
        outputs=model.get_intermediate_layers(batch,n=list(INDICES),reshape=False,return_class_token=False,norm=True)
    if len(outputs)!=4:raise ValueError('Unexpected number of taps')
    result={}
    for layer,value in zip(TAPS,outputs):
        if tuple(value.shape)!=(1,int(grid[0])*int(grid[1]),384):raise ValueError('Patch token shape mismatch')
        arr=value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
        if arr.dtype!=np.float32 or not np.isfinite(arr).all():raise ValueError('Dtype or finite check failed')
        result[layer]=arr[0].copy()
    return result


def compare_l12(actual,reference,*,atol):
    if not np.isfinite(atol) or atol<0:raise ValueError('Predeclared tolerance required')
    actual=np.asarray(actual);reference=np.asarray(reference)
    if actual.shape!=reference.shape or actual.dtype!=np.float32 or reference.dtype!=np.float32 or not np.isfinite(actual).all() or not np.isfinite(reference).all():raise ValueError('Incompatible L12 feature arrays')
    err=float(np.max(np.abs(actual.astype(np.float64)-reference.astype(np.float64))))
    if err>atol:raise ValueError('L12 feature mismatch')
    return {'max_abs_error':err,'atol':atol,'elements':int(actual.size)}
