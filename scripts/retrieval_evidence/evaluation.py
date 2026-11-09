"""Pure scoring-support and paired-decision logic; no GT loader or test tuning."""
import numpy as np


def scoring_support(grid,keep,gt):
    grid=np.asarray(grid);keep=np.asarray(keep);gt=np.asarray(gt)
    if grid.ndim!=2 or grid.shape!=keep.shape or gt.ndim!=2:
        raise ValueError('Scoring support geometry mismatch')
    if not np.isfinite(grid).all():raise ValueError('Nonfinite score map')
    gh,gw=grid.shape;h,w=gt.shape
    k=max(1,int(grid.size*.01))
    cells=np.lexsort((np.arange(grid.size),-grid.ravel()))[:k]
    integral=np.pad((gt>0).astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    supported=[]
    for cell in cells:
        r,c=divmod(int(cell),gw)
        if not keep[r,c] or grid[r,c]<=0:continue
        y0=r*h//gh;y1=((r+1)*h+gh-1)//gh
        x0=c*w//gw;x1=((c+1)*w+gw-1)//gw
        count=integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0]
        if count>0:supported.append(int(cell))
    return dict(supported=bool(supported),supported_scoring_cells=supported,
                topk_cells=cells.tolist(),support_kind='coarse_positive_area_not_causal')


def paired_decisions(base,candidate):
    """Rows: dataset/class/image/label/pred/gt_supported; fixed alarm supplied."""
    def key(r):return r['dataset'],r['class_name'],r['image']
    a={key(r):r for r in base};b={key(r):r for r in candidate}
    if len(a)!=len(base) or len(b)!=len(candidate) or a.keys()!=b.keys():
        raise ValueError('Missing/duplicate/extra paired records')
    rows=[];groups={}
    for k in a:
        x,y=a[k],b[k]
        if x['label']!=y['label'] or x['label'] not in (0,1) or x['pred'] not in (0,1) or y['pred'] not in (0,1):
            raise ValueError('Paired label/pred mismatch')
        cl=k[0]+'/'+k[1]
        g=groups.setdefault(cl,dict(new_fp=0,removed_fp=0,rescued=0,lost=0,gt_rescued=0,
                    base_fp=0,base_fn=0,candidate_fp=0,candidate_fn=0))
        if not x['label']:
            g['base_fp']+=x['pred'];g['candidate_fp']+=y['pred']
            change='new_fp' if y['pred']>x['pred'] else 'removed_fp' if y['pred']<x['pred'] else None
        else:
            g['base_fn']+=1-x['pred'];g['candidate_fn']+=1-y['pred']
            change='rescued' if y['pred']>x['pred'] else 'lost' if y['pred']<x['pred'] else None
            if change=='rescued' and y['gt_supported']:g['gt_rescued']+=1
        if change:
            g[change]+=1
            rows.append(dict(dataset=k[0],class_name=k[1],image=k[2],change=change,
                             gt_supported=bool(y.get('gt_supported',False))))
    return dict(groups=groups,changed=rows,
                GT_protection=all(g['gt_rescued']>=g['lost'] for g in groups.values()),
                per_class_FN_protection=all(g['candidate_fn']<=g['base_fn'] for g in groups.values()))
