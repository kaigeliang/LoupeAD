"""Second-formula CPU audit and fixed-example figure for cached TOP2007 analysis.

Usage: --bundle INPUTS --root OUTPUT_WITH_extraction_AND_comparison
Does not import the extractor or change its scores. No GPU/model dependencies.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:
        return json.load(f)


def key(r):
    return r['class_name'],r['seed'],r['condition'],r['image']


def run(bundle, root):
    protocol=read(bundle/'protocol.json'); pins={}
    for stage in ('extraction','comparison'):
        receipt=read(root/stage/'receipt.json'); pins[f'{stage}/receipt.json']=sha(root/stage/'receipt.json')
        for n,h in receipt['artifacts'].items():
            assert sha(root/stage/n)==h
            pins[f'{stage}/{n}']=h
    for n,h in protocol['bundle_sha256'].items():
        assert sha(bundle/n)==h
    with gzip.open(root/'extraction/rows.jsonl.gz','rt') as f:
        rows={key(r):r for r in map(json.loads,f)}
    with gzip.open(bundle/'predictions.jsonl.gz','rt') as f:
        pred={key(r):r for r in map(json.loads,f)}
    idx={(r['class_name'],r['condition'],r['image']):r for r in read(bundle/'index.json')}
    cal=read(bundle/'normal_calibration.json'); checks=0
    for k,r in rows.items():
        p=pred[k]; tau=cal[f'{k[0]}_s{k[1]}']['thresholds']['HF']
        assert r['TOP_only']==(p['scores']['TOP2007']>tau and p['scores']['MAX']<=tau)
        assert abs(r['raw_top']-p['top2007'])<1e-10
        assert r['GT_pixels']==idx[k[0],k[2],k[3]]['mask448_pixels']
        assert 0<=r['top_small_pixels']<=r['top_GT_pixels']<=r['top_halo14_pixels']<=2007
        assert r['top_GT_pixels_min_ties']<=r['top_GT_pixels']<=r['top_GT_pixels_max_ties']
        assert r['no_halo14_top_mean']<=r['no_GT_top_mean']+1e-10<=r['raw_top']+2e-10
        assert r['no_GT_still_TOP_alarm']==(r['no_GT_top_mean']>r['raw_TOP_cutoff_HF'])
        assert r['no_halo14_still_TOP_alarm']==(r['no_halo14_top_mean']>r['raw_TOP_cutoff_HF'])
        assert 0<=r['clean_support_iou']<=1
        if k[2]=='clean': assert r['clean_support_iou']==1
        checks+=1
    def choose(name,r):
        if name=='revoked_TOPonly_small': return r['has_small'] and r['TOP_only'] and not r['BOX14']
        if name=='revoked_TOPonly_normal': return not r['label'] and r['TOP_only'] and not r['BOX14']
        if name=='all_TOPonly_small': return r['has_small'] and r['TOP_only']
        if name=='GT_supported_TOPonly_small': return r['has_small'] and r['TOP_only'] and r['top_small_pixels']>0
        if name=='all_TOPonly_normal': return not r['label'] and r['TOP_only']
        raise ValueError(name)
    assert sum(choose('revoked_TOPonly_small',r) for r in rows.values())==52
    assert sum(choose('revoked_TOPonly_normal',r) for r in rows.values())==115
    summary=read(root/'comparison/summary.json'); auc_checks=0
    for c in summary['comparisons']:
        subset=[r for r in rows.values() if (c['class_name']=='all' or r['class_name']==c['class_name']) and (c['condition']=='all' or r['condition']==c['condition'])]
        for feature,value in c['AUC'].items():
            aa=[r[feature] for r in subset if choose(c['positive'],r) and r[feature] is not None]
            bb=[r[feature] for r in subset if choose(c['negative'],r) and r[feature] is not None]
            if not aa or not bb: assert value is None
            else:
                sign=1 if protocol['features'][feature]=='higher' else -1
                a=sign*np.asarray(aa)[:,None];b=sign*np.asarray(bb)[None,:]
                direct=float(((a>b)+.5*(a==b)).mean())
                assert abs(direct-value)<1e-12
            auc_checks+=1
    pairs=read(root/'comparison/matched_pairs.json.gz')
    for pair in pairs:
        prefix=pair['class_name'],pair['seed'],pair['condition']
        a,b=rows[prefix+(pair['positive_image'],)],rows[prefix+(pair['negative_image'],)]
        assert abs(a['TOP_margin']-b['TOP_margin'])<=.5 and abs(a['MAX_margin']-b['MAX_margin'])<=.5
        for feature,direction in protocol['features'].items():
            if a[feature] is None or b[feature] is None: assert pair[feature] is None
            else:
                direct=.5 if a[feature]==b[feature] else float((a[feature]>b[feature])==(direction=='higher'))
                assert direct==pair[feature]
    keys=[tuple(k) for k in read(root/'extraction/examples.json')]
    arrays=np.load(root/'extraction/examples.npz'); example_checks=0
    for i,k in enumerate(keys):
        hf,gt,top=arrays['hf'][i],arrays['gt'][i],arrays['top'][i]; r=rows[k]
        assert hashlib.sha256(hf.tobytes()).hexdigest()==pred[k]['HF_payload_sha256']
        select=np.argsort(-hf.ravel().astype(float),kind='stable')[:2007]
        assert set(select)==set(np.flatnonzero(top))
        assert int((gt & top).sum())==r['top_GT_pixels']
        assert abs(float(hf[gt & top].sum(dtype=float)/hf[top].sum(dtype=float))-r['GT_mass_fraction'])<1e-12
        # Direct graph flood-fill, independent of ndimage component labelling.
        remaining=set(map(int,select)); sizes=[]
        while remaining:
            stack=[remaining.pop()]; size=0
            while stack:
                p=stack.pop();size+=1;y,x=divmod(p,448)
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        if 0<=y+dy<448 and 0<=x+dx<448:
                            q=(y+dy)*448+x+dx
                            if q in remaining:remaining.remove(q);stack.append(q)
            sizes.append(size)
        assert max(sizes)/2007==r['largest_component_fraction']
        assert abs(2007**2/sum(n*n for n in sizes)-r['effective_components'])<1e-12
        example_checks+=1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    pairs_for_plot=protocol['exemplar_pairs']; fig,axes=plt.subplots(len(pairs_for_plot),4,figsize=(14,3.8*len(pairs_for_plot)))
    for row,pair in enumerate(pairs_for_plot):
        indices=[keys.index(tuple(pair[n])) for n in ('positive','negative')]
        vmax=max(float(arrays['hf'][i].max()) for i in indices)
        for j,i in enumerate(indices):
            k=keys[i];r=rows[k];hf,gt,top=arrays['hf'][i],arrays['gt'][i],arrays['top'][i]
            axes[row,2*j].imshow(hf,cmap='magma',vmin=0,vmax=vmax)
            axes[row,2*j+1].imshow(top,cmap=ListedColormap(['#f1f1f1','#2864a8']),vmin=0,vmax=1)
            for ax in axes[row,2*j:2*j+2]:
                if gt.any():ax.contour(gt,levels=[.5],colors=['#ff235a'],linewidths=.8)
                ax.set_xticks([]);ax.set_yticks([])
            axes[row,2*j].set_title(f'{k[0]} / {k[2]} / seed{k[1]}\n{"Small-containing anomaly" if j==0 else "Normal FP"} {Path(k[3]).name}',fontsize=9)
            axes[row,2*j+1].set_title(f'TOP2007 support; GT in pink\nGT overlap {r["top_GT_pixels"]}/2007; TOP margin {r["TOP_margin"]:.2f}',fontsize=9)
    fig.suptitle('Fixed matched examples: cached HF heatmaps and TOP2007 support\nDiagnostic GT overlay; no RGB semantics or deployed selection rule',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(root/'fixed_examples.png',dpi=145);plt.close(fig)
    result=dict(status='PASS_SECOND_FORMULA_SAME_AUTHOR_CPU_AUDIT',source_sha256=sha(__file__),input_sha256=pins,
                all_row_checks=checks,brute_force_AUC_checks=auc_checks,matched_pair_checks=len(pairs),full_sort_and_graph_example_checks=example_checks,
                GPU_calls=0,new_models=0,limitation='Same-author verification; WH support arithmetic and every non-example spatial feature not independently reconstructed.',
                figure_sha256=sha(root/'fixed_examples.png'))
    save_path=root/'audit.json';assert not save_path.exists();save_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();run(a.bundle,a.root)
