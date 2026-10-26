"""GT-free peak sampling and bounded exact CPU matching for latent diagnostics."""
import numpy as np

def locate(xy,native_wh,boxes):
    x,y=map(float,xy);w,h=native_wh
    if not (0<=x<448 and 0<=y<448):raise ValueError('canvas point outside448')
    # Continuous native edge coordinates of the center of the canvas pixel.
    nx,ny=(x+.5)*w/448,(y+.5)*h/448;choices=[]
    for tile,(x0,y0,x1,y1) in enumerate(boxes):
        if x0<=nx<x1 and y0<=ny<y1:
            fx,fy=(nx-x0)/(x1-x0),(ny-y0)/(y1-y0)
            choices.append((min(fx,1-fx,fy,1-fy),-tile,fx*32-.5,fy*32-.5))
    if not choices:raise ValueError('peak has no native crop support')
    margin,negative_tile,tx,ty=max(choices)
    return dict(tile=-negative_tile,native_edge_xy=[nx,ny],token_xy=[tx,ty],margin=margin,
                clamped=not (0<=tx<=31 and 0<=ty<=31))

def sample(grid,token_xy):
    if grid.shape!=(32,32,384):raise ValueError('expected32x32x384')
    x,y=np.clip(token_xy,0,31);x0,y0=int(np.floor(x)),int(np.floor(y));x1,y1=min(x0+1,31),min(y0+1,31);a,b=x-x0,y-y0
    corners=grid[[y0,y0,y1,y1],[x0,x1,x0,x1]].astype(np.float64)
    v=np.array([(1-b)*(1-a),(1-b)*a,b*(1-a),b*a])@corners
    norm=np.linalg.norm(v)
    if not np.isfinite(v).all() or norm<=1e-12:raise ValueError('invalid interpolated vector')
    return np.asarray(v/norm,dtype=np.float32)

def nearest(query,bank,q_chunk=32,b_chunk=4096):
    if query.ndim!=2 or bank.ndim!=2 or query.shape[1]!=bank.shape[1] or not len(bank):raise ValueError('bad NN shapes')
    distances=[];indices=[]
    for start in range(0,len(query),q_chunk):
        q=query[start:start+q_chunk].astype(np.float64);q2=(q*q).sum(1);best=np.full(len(q),np.inf);at=np.full(len(q),-1)
        for offset in range(0,len(bank),b_chunk):
            b=bank[offset:offset+b_chunk].astype(np.float64);d=q2[:,None]+(b*b).sum(1)[None,:]-2*q@b.T;j=d.argmin(1);v=d[np.arange(len(q)),j];improve=v<best
            best[improve]=v[improve];at[improve]=j[improve]+offset
        # Direct residual norm at selected match avoids cancellation in saved distance.
        residual=q-bank[at].astype(np.float64);distances.extend(np.linalg.norm(residual,axis=1));indices.extend(at.tolist())
    return np.array(distances),np.array(indices,dtype=np.int64)

def checks():
    boxes=[[0,0,256,256],[192,0,448,256],[0,192,256,448],[192,192,448,448]]
    assert locate((0,0),(448,448),boxes)['tile']==0
    assert locate((447,447),(448,448),boxes)['tile']==3
    assert locate((223.5,223.5),(448,448),boxes)['tile']==0
    p=locate((3.5,3.5),(448,448),boxes);assert p['token_xy']==[0.,0.]
    rng=np.random.default_rng(20261026);a=rng.normal(size=(32,32,384)).astype('float32');a/=np.linalg.norm(a,axis=-1,keepdims=True)
    assert np.allclose(sample(a,[0,0]),a[0,0],atol=1e-7)
    v=(a[3,2].astype(float)+a[3,3]+a[4,2]+a[4,3])/4;v/=np.linalg.norm(v);assert np.allclose(sample(a,[2.5,3.5]),v,atol=1e-7)
    assert np.array_equal(sample(a,[-.4,32.]),sample(a,[0,31]))
    bank=a.reshape(-1,384);q=np.stack([bank[1],sample(a,[2.5,3.5])]);d,idx=nearest(q,bank,q_chunk=1,b_chunk=123)
    direct=np.linalg.norm(q[:,None].astype(float)-bank[None,:].astype(float),axis=2);assert np.array_equal(idx,direct.argmin(1));assert np.allclose(d,direct.min(1),atol=1e-12)
    dd,jj=nearest(q,np.concatenate([bank,bank]),b_chunk=123);assert np.array_equal(jj,idx) and np.array_equal(dd,d)
    return dict(status='PASS_SYNTHETIC_LATENT_CORE',checks=['native_pixel_center_mapping','native_overlap_tie_first_tile','edge_clamp','bilinear_then_L2','FP64_chunked_NN_direct_oracle','duplicate_bank_tie_first_index'],GPU_calls=0)
