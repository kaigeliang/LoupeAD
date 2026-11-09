"""Metadata-only source selection, source-exclusive episodes and normal proxies."""
import hashlib
from pathlib import Path

import numpy as np


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,('AB016-v1',)+parts)).encode()).digest()[:8],'big')


def source_id(dataset,image):
    return dataset+'|'+image


def candidate_manifest(manifests,selection,spec,protected=()):
    """Does not open images. Old cal/val/threshold roles remain excluded."""
    forbidden = set(tuple(x) for x in protected)
    aux = set(spec['auxiliary_normal_budget']['classes'])
    forbidden_hashes = set()
    pools = {}
    for ds,manifest in manifests.items():
        threshold = {p for group in manifest.get('p3_normal_split',{}).values()
                     for p in group.get('normal_threshold',[])}
        for cl,record in selection['datasets'][ds]['classes'].items():
            forbidden.update((ds,p) for p in record['calibration'])
        for row in manifest['samples']:
            cl = row['class_name'];im = row['image'];audit = row['image_audit']
            eligible = (f'{ds}/{cl}' in aux and row['official_split']=='train'
                        and row['role']=='train' and row['label']==0
                        and row.get('mask') is None and im not in threshold
                        and 'confirmation' not in str(row.get('exposure','')).lower()
                        and (ds,im) not in forbidden)
            hashes = [audit.get('sha256'),audit.get('decoded_sha256')]
            if not eligible:
                forbidden_hashes.update(h for h in hashes if h)
                continue
            pools.setdefault(f'{ds}/{cl}',[]).append(dict(
                dataset=ds,class_name=cl,image=im,source_id=source_id(ds,im),
                byte_sha256=hashes[0],decoded_sha256=hashes[1],
                size_wh=audit['size_wh'],official_split='train',prior_role='train'))
    chosen=[];counts={};used=set()
    for cls in spec['auxiliary_normal_budget']['classes']:
        rows = sorted(pools.get(cls,[]),key=lambda r:r['image'])
        accepted=[]
        for row in rows:
            hashes={row['byte_sha256'],row['decoded_sha256']}
            if None in hashes or hashes & (forbidden_hashes|used):
                continue
            accepted.append(row);used.update(hashes)
            if len(accepted)==12:break
        counts[cls]=dict(role_eligible=len(rows),selected=len(accepted))
        if len(accepted)!=12:
            raise ValueError(f'{cls}: fewer than12 eligible distinct metadata sources')
        for j,row in enumerate(accepted):
            row['role']='fit' if j<9 else 'proxy_val'
        chosen.extend(accepted)
    if len(chosen)!=276 or len({r['source_id'] for r in chosen})!=276:
        raise ValueError('Auxiliary source identity count mismatch')
    return dict(status='METADATA_CANDIDATE_NOT_IMAGE_QUALIFIED',execution_permitted=False,
                sources=chosen,counts=counts,fit=207,proxy_val=69,
                qualified=False,near_duplicate_and_capture_group_status='UNAVAILABLE_NOT_PASS',
                caveat='Byte/decoded identities from old metadata only. No new image decoding; '
                       'near-duplicate/capture groups and current file bytes not qualified.')


def episode(sources,step,validation=False):
    classes=sorted({r['dataset']+'/'+r['class_name'] for r in sources})
    rng=np.random.default_rng(stable_seed('episode',step,'val' if validation else 'fit'))
    cls=classes[int(rng.integers(len(classes)))]
    fit=sorted([r for r in sources if r['dataset']+'/'+r['class_name']==cls and r['role']=='fit'],
               key=lambda r:r['source_id'])
    val=sorted([r for r in sources if r['dataset']+'/'+r['class_name']==cls and r['role']=='proxy_val'],
               key=lambda r:r['source_id'])
    if len(fit)!=9 or len(val)!=3:raise ValueError('Episode requires9fit/3val originals')
    q=(val if validation else fit)[int(rng.integers(3 if validation else 9))]
    available=[r for r in fit if r['source_id']!=q['source_id']]
    order=rng.permutation(len(available))[:8]
    a=sorted([available[int(j)] for j in order[:4]],key=lambda r:r['source_id'])
    b=sorted([available[int(j)] for j in order[4:]],key=lambda r:r['source_id'])
    ids=[q['source_id']]+[r['source_id'] for r in a+b]
    if len(set(ids))!=9:raise ValueError('Query/bank original-source overlap')
    return dict(class_key=cls,query=q,bank_a=a,bank_b=b,step=int(step),validation=validation)


def proxy(rgb,keep,source,kind):
    """One deterministic edit per source/family, with explicit unsupported cases.

    No encoder, file loading, GT, proposal-score selection or retry loop.
    """
    rgb=np.asarray(rgb)
    keep=np.asarray(keep)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1:
        raise ValueError('Expected preparedRGB[0,1]')
    h,w=rgb.shape[:2];gh,gw=keep.shape
    if h!=gh*14 or w!=gw*14 or keep.dtype!=bool:raise ValueError('Proxy canvas mismatch')
    out=rgb.copy();mask=np.zeros((h,w),bool)
    seed=stable_seed('proxy',source,kind)
    record=dict(source_id=source,kind=kind,seed=int(seed),supported=True)
    if kind=='sham':
        gamma=.95 if stable_seed('sham-parity',source)%2==0 else 1.05
        return np.power(out,gamma),mask,{**record,'gamma':gamma,'normal':True}
    if kind not in ('self_paste','local_erase','scratch'):raise ValueError(kind)
    # The upper-left token anchors a2x2 edit. Full1token outer ring is available.
    legal=[(y,x) for y in range(1,gh-2) for x in range(1,gw-2) if keep[y,x]]
    if not legal:return out,mask,{**record,'supported':False,'reason':'no legal anchor'}
    y,x=legal[seed%len(legal)];yy,xx=14*y,14*x
    record.update(anchor_token=[y,x])
    if kind=='self_paste':
        donors=[(a,b) for a in range(gh-1) for b in range(gw-1)
                if a+2<=y or y+2<=a or b+2<=x or x+2<=b]
        if not donors:return out,mask,{**record,'supported':False,'reason':'no disjoint donor'}
        a,b=donors[stable_seed('donor',source,kind)%len(donors)]
        out[yy:yy+28,xx:xx+28]=rgb[14*a:14*a+28,14*b:14*b+28]
        mask[yy:yy+28,xx:xx+28]=True;record['donor_token']=[a,b]
    elif kind=='local_erase':
        ring=rgb[yy-14:yy+42,xx-14:xx+42]
        valid=np.ones((56,56),bool);valid[14:42,14:42]=False
        out[yy:yy+28,xx:xx+28]=np.median(ring[valid],axis=0)
        mask[yy:yy+28,xx:xx+28]=True
    else:
        horizontal=bool(seed&1);width=1 if seed&2 else 3
        cy,cx=yy+7,xx+7
        if horizontal:mask[cy-width//2:cy+width//2+1,cx-14:cx+14]=True
        else:mask[cy-14:cy+14,cx-width//2:cx+width//2+1]=True
        out[mask]=1-np.median(rgb,axis=(0,1))
        record.update(horizontal=horizontal,width=width,length=28)
    record['changed_pixels']=int(np.any(out!=rgb,axis=-1).sum())
    return out,mask,record


def patch_labels(pixel_mask,heldout_scratch=False):
    h,w=pixel_mask.shape
    if h%14 or w%14:raise ValueError('Proxy mask geometry mismatch')
    area=np.asarray(pixel_mask,np.float32).reshape(h//14,14,w//14,14).mean((1,3))
    labels=np.full(area.shape,-1,np.int8)
    labels[area==0]=0
    labels[area>0 if heldout_scratch else area>=.5]=1
    return labels,area


def sampled_cells(normal_a,normal_b,normal_keep,positive_labels,positive_keep,step):
    if normal_a.shape!=normal_b.shape or normal_a.shape!=normal_keep.shape:
        raise ValueError('Paired normal geometry differs')
    rng=np.random.default_rng(stable_seed('sampler',step))
    cells=np.flatnonzero(normal_keep.ravel())
    if not len(cells):raise ValueError('No normal training cells')
    values=(normal_a.ravel()[cells]+normal_b.ravel()[cells])*.5
    top=np.lexsort((cells,-values))[:max(1,int(np.ceil(.1*len(cells))))]
    normal=np.concatenate((rng.choice(cells,64,replace=True),rng.choice(cells[top],64,replace=True)))
    positive=np.flatnonzero((positive_labels==1).ravel()&positive_keep.ravel())
    edited=rng.choice(positive,128,replace=True) if len(positive) else np.empty(0,np.int64)
    return normal,edited
