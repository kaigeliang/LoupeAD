"""Exact top-k contribution accounting; posthoc cache-only supplement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--analysis',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    assert not args.out.exists()
    inputs=json.loads((args.analysis/'input_manifest.json').read_text())
    manifest={(r['id'],r['condition']):r for r in inputs}
    events=json.loads((args.analysis/'new_errors.json').read_text())
    result=[]
    for event in events:
        row={k:event[k] for k in ('id','condition','event','threshold')}
        for condition,name in [('clean','clean'),(event['condition'],'observed')]:
            r=manifest[event['id'],condition]
            f=args.run/r['map_file'];mf=args.run/r['mask_file']
            assert sha(f)==r['map_sha256'] and sha(mf)==r['mask_sha256']
            with np.load(f,allow_pickle=False) as z:
                raw=z['views'][0,0].astype('float64').ravel();keep=z['keep'].ravel().astype(bool)
            with np.load(mf,allow_pickle=False) as z:
                gt=z['gt_fraction'].ravel();valid=z['valid_fraction'].ravel()==1
            d=raw*keep;k=max(1,int(.01*d.size));top=np.argsort(-d,kind='stable')[:k]
            g=gt[top]>0
            vals=d[top]
            stats=dict(k=k,score=float(vals.mean()),peak=float(vals[0]),
                       remaining_mean=float(vals[1:].mean()),GT_topk_count=int(g.sum()),
                       GT_supported_contribution=float(vals[g].sum()/k),
                       no_GT_support_contribution=float(vals[~g].sum()/k),
                       GT_max=float(d[gt>0].max()) if gt.any() else None,
                       above_threshold_total=int((d>event['threshold']).sum()),
                       above_threshold_GT=int(((d>event['threshold'])&(gt>0)).sum()),
                       topk_score_values=vals.tolist(),topk_indices=top.tolist(),
                       topk_GT_fraction=gt[top].tolist(),topk_keep=keep[top].tolist(),
                       outside_keep_GT_cells=int(((~keep)&(gt>0)).sum()),
                       invalid_contribution=float(vals[~valid[top]].sum()/k),
                       raw_topk_new_cells=int((~keep[np.argsort(-raw,kind='stable')[:k]]).sum()))
            assert abs(stats['score']-event[name+'_score'])<1e-12
            assert abs(stats['score']-stats['GT_supported_contribution']-stats['no_GT_support_contribution'])<1e-12
            row[name]=stats
        a,b=row['clean'],row['observed'];k=a['k'];assert k==b['k']
        row['delta']={key:b[key]-a[key] for key in ('score','peak','remaining_mean','GT_supported_contribution','no_GT_support_contribution')}
        row['peak_score_delta']=(b['peak']-a['peak'])/k
        row['remaining_score_delta']=(b['remaining_mean']-a['remaining_mean'])*(k-1)/k
        assert abs(row['peak_score_delta']+row['remaining_score_delta']-row['delta']['score'])<1e-12
        result.append(row)
    args.out.mkdir(parents=True)
    (args.out/'contributors.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fn=[r for r in result if r['event']=='new_FN']
    fig,axs=plt.subplots(2,4,figsize=(13,6),sharex=True)
    for ax,r in zip(axs.ravel(),fn):
        a,b=r['clean'],r['observed'];x=np.arange(1,a['k']+1)
        ax.plot(x,a['topk_score_values'],'o-',label='clean',markersize=3)
        ax.plot(x,b['topk_score_values'],'o-',label='observed',markersize=3)
        ax.axhline(r['threshold'],color='black',linestyle='--',linewidth=.8,label='image threshold')
        ax.set_title(r['id'].split('/')[-1]+' / '+r['condition'],fontsize=9)
        ax.set_xlabel('Distance rank')
    axs[0,0].legend(fontsize=7)
    fig.suptitle('All 8 new FN events: strong peaks, lower top-15 mean\nSorted ranks are not spatially corresponding patches',fontsize=11)
    fig.tight_layout();fig.savefig(args.out/'fn_rank_profiles.png',dpi=140);plt.close(fig)
    receipt=dict(status='COMPLETE_CPU_SELF_CHECK',model_forwards=0,raw_image_decodes=0,
                 script_sha256=sha(__file__),analysis_receipt_sha256=sha(args.analysis/'receipt.json'),
                 events=17,identity_tolerance=1e-12,outputs={f.name:sha(f) for f in args.out.iterdir()})
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    for r in fn:
        print(r['id'].split('/')[-1],r['condition'],json.dumps(r['delta']))


if __name__=='__main__':
    main()
