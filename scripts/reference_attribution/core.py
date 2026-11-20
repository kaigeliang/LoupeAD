"""Pure descriptive primitives: no model, nearest-neighbour search, or fitting."""
import numpy as np


def geometry(original_wh, grid):
    w,h=map(int,original_wh); gh,gw=map(int,grid)
    if min(w,h,gh,gw)<=0: raise ValueError('Invalid geometry')
    if w<=h: rw,rh=448,int(448*h/w)
    else: rh,rw=448,int(448*w/h)
    if (rh//14,rw//14)!=(gh,gw): raise ValueError('Official resize/crop geometry mismatch')
    return {'original_wh':[w,h], 'resized_hw':[rh,rw], 'cropped_hw':[gh*14,gw*14],
            'discarded_bottom_right':[rh-gh*14,rw-gw*14]}


def occupancy(mask, grid, method):
    import cv2
    m=np.asarray(mask)
    if m.ndim!=2 or not np.isin(m,[0,1,255]).all(): raise ValueError('Expected binary 2D mask')
    g=geometry((m.shape[1],m.shape[0]),grid); rh,rw=g['resized_hw']; gh,gw=grid
    interp={'area':cv2.INTER_AREA,'nearest':cv2.INTER_NEAREST}[method]
    resized=cv2.resize((m>0).astype(np.float32),(rw,rh),interpolation=interp)
    cropped=resized[:gh*14,:gw*14]
    if method=='nearest': return cv2.resize(cropped,(gw,gh),interpolation=cv2.INTER_NEAREST),g
    return cropped.reshape(gh,14,gw,14).mean(axis=(1,3)),g


def distribution(x):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if not len(x): return {'n':0,'mean':None,'median':None,'q90':None,'q95':None}
    q=np.quantile(x,[.5,.9,.95],method='linear')
    return {'n':int(len(x)),'mean':float(x.mean()),'median':float(q[0]),'q90':float(q[1]),'q95':float(q[2])}


def top_indices(grid):
    x=np.asarray(grid).ravel(); k=max(1,int(x.size*.01))
    return np.argsort(x,kind='stable')[-k:]


def validate_arrays(z,tol=2e-6):
    needed={'source_distance','full','loo','keep','winner','margin','influence'}
    if not needed.issubset(z): raise ValueError('Missing arrays')
    f=z['full']; shape=f.shape
    if len(shape)!=2 or z['source_distance'].shape!=(4,*shape) or z['loo'].shape!=(4,*shape) or z['influence'].shape!=(4,*shape): raise ValueError('Distance shape')
    if any(z[k].shape!=shape for k in ('keep','winner','margin')) or z['keep'].dtype!=np.bool_: raise ValueError('Grid/keep shape or dtype')
    if not np.issubdtype(z['winner'].dtype,np.integer) or np.any((z['winner']<0)|(z['winner']>3)): raise ValueError('Winner IDs')
    if any(not np.isfinite(z[k]).all() for k in ('source_distance','full','loo','margin','influence')): raise ValueError('Nonfinite')
    d=z['source_distance']; order=np.argsort(d,axis=0,kind='stable'); expected=d.min(axis=0)
    if not np.allclose(f,expected,atol=tol,rtol=0) or not np.array_equal(z['winner'],order[0]): raise ValueError('Full/winner mismatch')
    margin=np.take_along_axis(d,order[1:2],axis=0)[0]-expected
    if not np.allclose(z['margin'],margin,atol=tol,rtol=0): raise ValueError('Margin mismatch')
    for i in range(4):
        loo=np.min(np.delete(d,i,axis=0),axis=0); influence=loo-expected
        if not np.allclose(z['loo'][i],loo,atol=tol,rtol=0) or not np.allclose(z['influence'][i],influence,atol=tol,rtol=0) or not np.allclose(influence,np.where(order[0]==i,margin,0),atol=tol,rtol=0): raise ValueError('LOO/influence mismatch')
    if np.any(f[~z['keep']]!=0): raise ValueError('Nonkeep scores must be zero')


def image_metrics(z):
    f=z['full']; keep=z['keep']; win=z['winner']; top=top_indices(f); valid=int(keep.sum())>=len(top) and int(np.count_nonzero(f[keep]>0))>=len(top)
    share=(np.bincount(win[keep],minlength=4)/keep.sum()).tolist() if keep.any() else None
    top_share=(np.bincount(win.ravel()[top],minlength=4)/len(top)).tolist() if valid else None
    entropy=float(-sum(v*np.log(v) for v in top_share if v)/np.log(4)) if valid else None
    return {'keep_cells':int(keep.sum()),'all_cells':int(f.size),'kept_winner_share':share,'top_valid':bool(valid),'top_indices':top.tolist(),
            'top_winner_share':top_share,'top_max_share':max(top_share) if valid else None,'top_entropy':entropy,
            'keep_margin':distribution(z['margin'][keep]), 'top_margin':distribution(z['margin'].ravel()[top]) if valid else distribution([])}


def pixel_contributions(z,occ):
    keep=z['keep']; full=z['full']; winner=z['winner']; top=top_indices(full); base_top=np.zeros(full.size,bool);base_top[top]=True;base_top=base_top.reshape(full.shape)
    if occ.shape!=full.shape or np.any((occ<0)|(occ>1)): raise ValueError('Occupancy mismatch')
    k=len(top)
    bins={'zero':occ==0,'partial':(occ>0)&(occ<.5),'majority':occ>=.5}; out=[]
    for name,region in bins.items():
        use=region&keep; n=int(use.sum()); counts=np.bincount(winner[use],minlength=4) if n else np.zeros(4,dtype=int)
        for i in range(4):
            source=keep&(winner==i); inf=z['influence'][i]
            loo_top=np.zeros(full.size,bool);loo_top[top_indices(z['loo'][i])]=True;loo_top=loo_top.reshape(full.shape)
            added=loo_top&~base_top
            top_valid=bool(int(keep.sum())>=k and int(np.count_nonzero(full[keep]>0))>=k)
            loo_top_valid=bool(int(keep.sum())>=k and int(np.count_nonzero(z['loo'][i][keep]>0))>=k)
            top_source=base_top&keep&(winner==i); added_kept=added&keep
            overlap_source=float((top_source&(occ>0)).sum()/top_source.sum()) if top_valid and top_source.any() else None
            overlap_added=float((added_kept&(occ>0)).sum()/added_kept.sum()) if top_valid and loo_top_valid and added_kept.any() else None
            # The difference of two top-k sums decomposes exactly by region;
            # components are signed because top membership can change.
            k=len(top); component=float((np.where(loo_top,z['loo'][i],0)[region].sum()-np.where(base_top,full,0)[region].sum())/k)
            out.append({'bin':name,'source':i,'cells':int(region.sum()),'kept_cells':n,'winner_count':int(counts[i]),
                        'source_share_within_bin':float(counts[i]/n) if n else None,
                        'bin_share_within_source':float((source&region).sum()/source.sum()) if source.any() else None,
                        'best_distance':distribution(full[use]),'margin':distribution(z['margin'][use]),
                        'source_winner_distance':distribution(full[use & (winner==i)]),'source_winner_margin':distribution(z['margin'][use & (winner==i)]),
                        'influence':distribution(inf[use]),'full_top_source_count':int((base_top&use&(winner==i)).sum()) if top_valid else None,
                        'new_top_count':int((added&region&keep).sum()) if top_valid and loo_top_valid else None,
                        'top_source_gt_overlap_fraction':overlap_source,'new_top_gt_overlap_fraction':overlap_added,'signed_score_delta_component':component})
    return out


def stratified_image_bootstrap_difference(a,b,seed=20261109,repeats=2000,check=lambda:None):
    a=np.asarray(a,float); b=np.asarray(b,float)
    a=a[np.isfinite(a)];b=b[np.isfinite(b)]
    if not len(a) or not len(b): return {'n_a':len(a),'n_b':len(b),'difference':None,'ci95':None}
    rng=np.random.default_rng(seed); diffs=np.empty(repeats)
    for i in range(repeats):
        if i%100==0: check()
        diffs[i]=rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean()
    return {'n_a':len(a),'n_b':len(b),'difference':float(a.mean()-b.mean()),'ci95':np.quantile(diffs,[.025,.975]).tolist(),
            'unit':'image; stratified by class and error group'}
