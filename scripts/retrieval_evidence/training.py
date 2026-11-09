"""Fixed training API. Entry guard denies updates in the implementation contract."""
import time
import traceback

import numpy as np
import torch

from .core import ARMS, Evidence, EvidenceHead, paired_loss
from .data import episode, sampled_cells
from .runtime import permission, fresh_output, write_new, sha


def concatenate(a,b):
    if a.shuffled!=b.shuffled:raise ValueError('Mixed permutation provenance')
    return Evidence(**{k:torch.cat((getattr(a,k),getattr(b,k))) for k in vars(a) if k!='shuffled'},
                    shuffled=a.shuffled)


def make_training_pair(provider,ep,step,arm):
    normal_kind='normal' if step%2==0 else 'sham'
    edit_kind='self_paste' if (step//2)%2==0 else 'local_erase'
    na,nb=provider.matches(ep,normal_kind)
    ea,eb=provider.matches(ep,edit_kind)
    if not np.array_equal(na.keep,nb.keep) or not np.array_equal(ea.keep,eb.keep):
        raise ValueError('A/B query keep must be independent of bank')
    labels=provider.labels(ep['query'],edit_kind)
    normal,edited=sampled_cells(na.base,nb.base,na.keep,labels,ea.keep,step)
    # Sampling uses absolute grid cells; Matches.evidence accepts kept-cell rows.
    def gather(m,cells):
        positions=np.searchsorted(m.cells,cells)
        if not np.array_equal(m.cells[positions],cells):raise ValueError('Unkept sampled cell')
        return m.evidence(positions,shuffled=arm=='shuffled_reference')
    a=gather(na,normal);b=gather(nb,normal)
    y=torch.zeros(len(normal),dtype=torch.float32)
    if len(edited):
        a=concatenate(a,gather(ea,edited));b=concatenate(b,gather(eb,edited))
        y=torch.cat((y,torch.ones(len(edited),dtype=torch.float32)))
    return a,b,y


def train_heads(provider,destination,device='cpu',budget=None):
    """Provider supplies hash-qualified normal-only auxiliary features, never target."""
    c=permission('training')  # Before output creation, optimizer or feature access.
    if budget is None:raise PermissionError('Shared authorized workflow budget required')
    provider.require_qualified()
    positive_preflight=provider.positive_support_count()
    if sum(positive_preflight.values())==0:
        raise RuntimeError('Zero usable positive proxy cells; stopped before any update')
    out=fresh_output(destination);started=time.monotonic();records=[];updates=0
    try:
        for arm in ARMS:
            torch.manual_seed(0)
            head=EvidenceHead(arm).to(device).train()
            optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
            history=[];positive=0
            for step in range(2000):
                budget.check()
                if updates>=16000 or time.monotonic()-started>7200:raise RuntimeError('Training budget exceeded')
                ep=episode(provider.manifest['sources'],step)
                a,b,y=make_training_pair(provider,ep,step,arm)
                a=a.detached(device);b=b.detached(device);y=y.to(device)
                optimizer.zero_grad(set_to_none=True)
                za,zb=head(a),head(b)
                loss,parts=paired_loss(za,zb,y,arm)
                if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite loss')
                loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in head.parameters()):
                    raise RuntimeError('Nonfinite gradient')
                budget.before_update()
                optimizer.step();updates+=1;positive+=int((y==1).sum())
                budget.check()
                history.append(dict(step=step,loss=float(loss.detach()),
                                    **{k:float(v.detach()) for k,v in parts.items()},
                                    positives=int((y==1).sum())))
            if not positive:raise RuntimeError('No positive proxy supervision')
            file=out/(arm+'.pt')
            torch.save(dict(arm=arm,updates=2000,state_dict=head.state_dict(),
                            manifest_sha256=provider.manifest_sha256),file)
            write_new(out/(arm+'_history.json'),history)
            from .validation import proxy_validation
            diagnostic=proxy_validation(provider,head,budget,device)
            write_new(out/(arm+'_proxy_val.json'),diagnostic)
            records.append(dict(arm=arm,updates=2000,checkpoint=file.name,sha256=sha(file)))
        write_new(out/'training_seal.json',dict(status='TRAINING_SEALED_LAST2000_ONLY',
                    records=records,updates=updates,manifest_sha256=provider.manifest_sha256,
                    positive_preflight=positive_preflight,
                    elapsed_seconds=time.monotonic()-started,permissions=c['permissions']))
    except BaseException:
        write_new(out/'failure.json',dict(status='STOPPED',updates=updates,error=traceback.format_exc()))
        raise
    return records
