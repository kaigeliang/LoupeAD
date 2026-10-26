"""CPU masked-context registration and held-out center evidence.

448 and 896 views use exactly the same physical shift grid (-7..7 canvas
pixels). No center pixels enter registration or photometric fitting.
"""
import numpy as np
import cv2


def crop(rgb, xy, width, radius=0):
    half=width//2+radius
    x,y=xy
    def reflected(center,size):
        p=2*(size-1);v=np.arange(center-half,center+half)%p
        return np.where(v<size,v,p-v)
    xx,yy=reflected(x,rgb.shape[1]),reflected(y,rgb.shape[0])
    return rgb[yy[:,None],xx[None,:]].astype(np.float64)/255


def mask(width):
    m=np.ones((width,width),bool);c=width//4;start=(width-c)//2
    m[start:start+c,start:start+c]=False
    return m


def photometric(q,n,m):
    a=q[m];b=n[m];ma=a.mean(0);mb=b.mean(0)
    var=((b-mb)**2).mean(0);cov=((a-ma)*(b-mb)).mean(0)
    gain=np.clip(cov/np.maximum(var,1e-8),.5,2.)
    return gain,ma-gain*mb


def measure(q,n,m,gain=None,bias=None):
    if gain is None:gain,bias=photometric(q,n,m)
    scale=max(float(np.sqrt(((q[m]-q[m].mean(0))**2).mean())),.05)
    error=(q-(gain*n+bias))/scale
    context=float(np.sqrt((error[m]**2).mean()))
    pixel=np.sqrt((error[~m]**2).mean(1));count=20*(len(q)//56)**2
    center=float(np.sort(pixel)[-count:].mean())
    return dict(context=context,center=center,gain=gain.tolist(),bias=bias.tolist())


def registration(q,search,factor):
    width=len(q);radius=7*factor;m=mask(width);mf=m.astype(np.float32);count=float(m.sum())
    qm=q[m].mean(0);qvar=((q[m]-qm)**2).mean(0);cost=np.zeros((2*radius+1,2*radius+1),np.float64)
    for ch in range(3):
        source=search[:,:,ch].astype(np.float32)
        mean=cv2.matchTemplate(source,mf,cv2.TM_CCORR).astype(np.float64)/count
        second=cv2.matchTemplate(source*source,mf,cv2.TM_CCORR).astype(np.float64)/count
        cross=cv2.matchTemplate(source,(q[:,:,ch]*m).astype(np.float32),cv2.TM_CCORR).astype(np.float64)/count
        var=np.maximum(second-mean**2,0);cov=cross-mean*qm[ch]
        gain=np.clip(cov/np.maximum(var,1e-8),.5,2.)
        cost+=np.maximum(qvar[ch]+gain**2*var-2*gain*cov,0)/3
    reduced=cost[::factor,::factor]
    iy,ix=np.unravel_index(int(np.argmin(reduced)),reduced.shape)
    y,x=int(iy*factor),int(ix*factor)
    best=search[y:y+width,x:x+width];fixed=search[radius:radius+width,radius:radius+width]
    # Direct float64 refit/measurement at the selected shift, not subtractive moment error.
    aligned=measure(q,best,m);aligned['offset_xy']=[x-radius,y-radius]
    unaligned=measure(q,fixed,m);unaligned['offset_xy']=[0,0]
    return aligned,unaligned


def checks():
    rng=np.random.default_rng(20261026);search=rng.uniform(.05,.85,(140,140,3));q=search[10:122,20:132].copy()
    a,b=registration(q,search,2);assert a['offset_xy']==[6,-4] and a['center']<1e-10
    changed=q.copy();changed[42:70,42:70]=0
    c,_=registration(changed,search,2);assert c['offset_xy']==a['offset_xy'] and c['center']>.1
    assert np.allclose(c['gain'],a['gain']) and np.allclose(c['bias'],a['bias'])
    assert abs(c['context']-a['context'])<1e-12
    # Independent exhaustive spatial-loop oracle, using direct photometric least squares.
    direct=[];m=mask(112)
    for dy in range(0,29,2):
        for dx in range(0,29,2):direct.append((measure(q,search[dy:dy+112,dx:dx+112],m)['context'],dx-14,dy-14))
    best=min(direct);assert [best[1],best[2]]==a['offset_xy']
    rgb=rng.integers(0,256,(448,448,3),dtype=np.uint8)
    assert crop(rgb,(0,0),56,7).shape==(70,70,3)
    assert np.array_equal(crop(rgb,(0,0),56,7),np.pad(rgb,((35,35),(35,35),(0,0)),mode='reflect')[:70,:70].astype(np.float64)/255)
    return dict(status='PASS_SYNTHETIC_CPU_CHECKS',checks=['known_translation','center_exclusion_for_alignment_and_photometry','direct_exhaustive_shift_oracle','reflection_boundary_shape'],search_positions_each_resolution=225)
