"""Fixed interaction components from sealed 4x3 scalar view-score matrices."""
import numpy as np

def components(matrix):
 x=np.asarray(matrix,dtype=np.float64)
 if x.shape!=(4,3) or not np.isfinite(x).all():raise ValueError('MATRIX_MUST_BE_FINITE_4X3')
 def residual(z):return z-z.mean(axis=1,keepdims=True)-z.mean(axis=0,keepdims=True)+z.mean()
 shift=np.stack([np.roll(x[k],(0,1,2,0)[k]) for k in range(4)])
 r=residual(x);s=residual(shift)
 return {'rotation':float(x[:,1].mean()),'brightness':float(x[0,:].mean()),'avg12':float(x.mean()),'interaction':float(np.sqrt(np.mean(r*r))),'shuffled':float(np.sqrt(np.mean(s*s))),'rotation_dispersion':float(np.std(x.mean(axis=1))),'brightness_dispersion':float(np.std(x.mean(axis=0)))}

def fit_scale(values):
 x=np.asarray(values,dtype=np.float64)
 if x.shape!=(16,) or not np.isfinite(x).all():raise ValueError('FIT_NORMAL_COUNT')
 center=float(np.median(x));raw=float(1.4826*np.median(np.abs(x-center)));return {'median':center,'scale':max(raw,1e-6),'scale_floored':raw<1e-6}
