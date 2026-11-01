"""CPU audit: recover post-LayerNorm magnitude from unit direction and affine mean.

Usage: python audit_layernorm_norm.py PROJECT FEATURE_NPZ NEW_OUT_JSON
No model forward, GPU, labels, or fitting. Input is existing raw post-LN tokens.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

root, feature_path, out = map(Path, sys.argv[1:])
torch.set_num_threads(2)
weight = root/'weights/dinov2_vits14_pretrain.pth'
state = torch.load(weight, map_location='cpu', weights_only=True)
gamma = state['norm.weight'].double().numpy()
beta = state['norm.bias'].double().numpy()
assert np.all(gamma != 0)
b = float(np.sum(beta/gamma))
assert abs(b) > 1e-8, 'Affine-mean inversion not qualified'
data = np.load(feature_path)
norms, errors, denominators, mean_residual = [], [], [], []
for raw in data['features']:
    f = torch.from_numpy(raw)
    u = torch.nn.functional.normalize(f, dim=-1).double().numpy()
    y = raw.astype(np.float64)
    true = np.linalg.norm(y, axis=-1)
    denom = np.sum(u/gamma, axis=-1)
    assert np.all(np.abs(denom) > 1e-10)
    recovered = b/denom
    errors.extend((np.abs(recovered-true)/true).tolist())
    norms.extend(true.tolist())
    denominators.extend(np.abs(denom).tolist())
    mean_residual.extend(np.abs(np.mean((y-beta)/gamma, axis=-1)).tolist())
def quant(v):
    return dict(zip(['min','median','p99','max'], map(float,np.quantile(v,[0,.5,.99,1]))))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
result = {'status':'NORMAL_TOKEN_ALGEBRA_AUDIT_NOT_DETECTION',
          'views':len(data['keys']), 'tokens':len(norms), 'dimension':len(gamma),
          'affine_sum_beta_over_gamma':b, 'min_abs_gamma':float(np.min(np.abs(gamma))),
          'norm_quantiles':quant(norms), 'relative_norm_recovery_error':quant(errors),
          'abs_denominator':quant(denominators), 'pre_affine_mean_abs':quant(mean_residual),
          'formula':'r=sum(beta/gamma)/sum(u/gamma), y=r*u; LayerNorm pre-affine mean is zero',
          'sha256':{'features':sha(feature_path),'weights':sha(weight),'script':sha(Path(__file__)),
                    'wrapper':sha(root/'third_party/AnomalyDINO/src/backbones.py'),
                    'vit':sha(root/'third_party/dinov2/dinov2/models/vision_transformer.py')},
          'limits':['All cached views are normal; no anomaly separation or preservation evaluated.',
                    'Magnitude is not constant; inversion applies only when affine sum and denominator are nonzero.',
                    'Information recoverability does not make cosine and Euclidean scoring identical.',
                    'Does not recover pre-LayerNorm magnitude or prove that magnitude scoring cannot help.']}
with out.open('x') as f:
    json.dump(result,f,indent=2)
    f.write('\n')
print(json.dumps(result,indent=2))
