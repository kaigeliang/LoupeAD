"""Fixed normal-source-heldout proxy diagnostics; never checkpoint selection."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import stable_seed
from .retrieval import predict


def proxy_validation(provider,head,budget,device='cpu'):
    provider.require_qualified()
    records=[];labels=[];probabilities=[];base_scores=[]
    sources=provider.manifest['sources']
    for row in sorted((r for r in sources if r['role']=='proxy_val'),key=lambda r:r['source_id']):
        fit=sorted((r for r in sources if r['role']=='fit' and r['dataset']==row['dataset']
                    and r['class_name']==row['class_name']),key=lambda r:r['source_id'])
        rng=np.random.default_rng(stable_seed('proxy-val-banks',row['source_id']))
        order=rng.permutation(len(fit))[:8]
        ep=dict(query=row,bank_a=sorted([fit[int(j)] for j in order[:4]],key=lambda r:r['source_id']),
                bank_b=sorted([fit[int(j)] for j in order[4:]],key=lambda r:r['source_id']))
        for kind in ('normal','sham','self_paste','local_erase','scratch'):
            budget.check()
            a,b=provider.matches(ep,kind)
            ma,za=predict(head,a,device=device,check=budget.check)
            mb,zb=predict(head,b,device=device,check=budget.check)
            if not np.array_equal(a.keep,b.keep):raise ValueError('Proxy-val keep differs bybank')
            y=provider.labels(row,kind)
            use=a.keep&(y>=0)
            # Sigmoid only for diagnostic BCE probabilities; dense M stays unchanged.
            pa=torch.from_numpy(za).sigmoid().numpy();pb=torch.from_numpy(zb).sigmoid().numpy()
            labels.extend(y[use].astype(int).tolist())
            probabilities.extend(((pa[use]+pb[use])*.5).tolist())
            base_scores.extend(((a.base[use]+b.base[use])*.5).tolist())
            records.append(dict(source_id=row['source_id'],kind=kind,role='proxy_val',
                positive_cells=int(((y==1)&a.keep).sum()),valid_cells=int(use.sum()),
                bank_probability_mse=float(np.square(pa[use]-pb[use]).mean()) if use.any() else None,
                normal_grid_q95_a=float(np.quantile(ma[a.keep],.95)) if a.keep.any() and kind in ('normal','sham') else None,
                normal_grid_q95_b=float(np.quantile(mb[b.keep],.95)) if b.keep.any() and kind in ('normal','sham') else None))
    if len(records)!=69*5:raise ValueError('Proxy-val source/family count mismatch')
    auc=float(roc_auc_score(labels,probabilities)) if len(set(labels))==2 else None
    raw_auc=float(roc_auc_score(labels,base_scores)) if len(set(labels))==2 else None
    return dict(status='HELDOUT_NORMAL_SOURCE_PROXY_DIAGNOSTIC_ONLY',records=records,
                proxy_cell_AUROC=auc,original_distance_proxy_cell_AUROC=raw_auc,
                checkpoint_selection=False,true_defect_detection_evidence=False,
                head_step=2000,head_arm=head.arm)
