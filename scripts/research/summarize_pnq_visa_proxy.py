#!/usr/bin/env python3
"""Summarize sealed PNQ pilot evaluation without selecting parameters."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def summarize(evaluation,output):
    evaluation=Path(evaluation);output=Path(output)
    metrics=json.loads((evaluation/'metrics.json').read_text());rows=json.loads((evaluation/'per_image.json').read_text());components=json.loads((evaluation/'components.json').read_text())
    lookup={(r['id'],r['arm']):r for r in rows};changes=[];risks=[];aggregate=[]
    for arm in ['official','clean_pca','augmented_pca','synthetic_pnq']:
        selected=[r for r in metrics if r['arm']==arm];cc=[r for r in components if r['arm']==arm]
        images=[r for r in rows if r['arm']==arm]
        aggregate.append({'arm':arm,'fp':sum(r['fp'] for r in selected),'fn':sum(r['fn'] for r in selected),'image_auroc_macro':float(np.mean([r['image']['auroc'] for r in selected])),'pixel_ap_macro':float(np.mean([r['pixel']['ap'] for r in selected])),'aupro_030_macro':float(np.mean([r['aupro_030'] for r in selected])),'component_hits':sum(r['hit'] for r in cc),'joint_component_hits':sum(r['joint_hit'] for r in cc),'component_count':len(cc),'mean_GT_token_retention':float(np.mean([r['gt_retention_sqrt_O'] for r in images if r.get('gt_retention_sqrt_O') is not None])) if arm!='official' else None})
        if arm=='official':continue
        for row in images:
            base=lookup[row['id'],'official']
            if row['alarm']!=base['alarm']:
                transition=('FN_to_TP' if row['alarm'] else 'TP_to_FN') if row['label'] else ('TN_to_FP' if row['alarm'] else 'FP_to_TN')
                changes.append({'id':row['id'],'class_name':row['class_name'],'arm':arm,'transition':transition,'baseline_score':base['score'],'score':row['score']})
        for lo,hi in zip([0,.25,.5,.75],[.25,.5,.75,1.00000001]):
            group=[r for r in images if r['label'] and r.get('baseline_top_observability') is not None and lo<=r['baseline_top_observability']<hi]
            risks.append({'arm':arm,'observability_low':lo,'observability_high':min(hi,1),'anomaly_images':len(group),'misses':sum(not r['alarm'] for r in group),'note':'fixed descriptive bins; no probability calibration or causal claim'})
    output.mkdir(exist_ok=False,parents=True)
    (output/'summary.json').write_text(json.dumps({'aggregate':aggregate,'risk_bins':risks,'interpretation':'128 historically exposed development images, single fixed K4 reference group; exact metrics in evaluation, no independent confirmation'},indent=2)+'\n')
    with (output/'changes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','class_name','arm','transition','baseline_score','score'],lineterminator='\n');writer.writeheader();writer.writerows(changes)
    print(json.dumps(aggregate,indent=2))
def render(run,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from evaluate_bnm import render_map
    run=Path(run);output=Path(output)
    protocol=json.loads((run/'protocol.json').read_text());parent=json.loads((Path(protocol['source_run'])/'protocol.json').read_text());root=Path(parent['data_root'])
    rows=json.loads((run/'predictions/manifest.json').read_text());records={r['id']:r for r in rows}
    comps=json.loads((run/'evaluation/components.json').read_text());lookup={(c['id'],c['component'],c['arm']):c for c in comps}
    lost=sorted({c['id'] for c in comps if c['arm']=='official' and c['hit'] and not lookup[c['id'],c['component'],'synthetic_pnq']['hit']})
    changes=list(csv.DictReader((output/'changes.csv').open()));changed=sorted({c['id'] for c in changes if c['arm']=='synthetic_pnq'})
    ids=list(dict.fromkeys(changed+lost))[:8]
    if not ids:return
    thresholds=json.loads((run/'thresholds.json').read_text());fig,axes=plt.subplots(len(ids),4,figsize=(12,3.4*len(ids)),squeeze=False)
    for i,id in enumerate(ids):
        r=records[id];z=np.load(run/'predictions'/r['file']);rgb=np.array(Image.open(root/id).convert('RGB'));mask=np.array(Image.open(root/r['mask'])) if r['label'] else np.zeros(rgb.shape[:2]);mask=mask[...,0] if mask.ndim==3 else mask
        base=render_map(z['grid_scores'][0],rgb.shape[:2]);pnq=render_map(z['grid_scores'][3],rgb.shape[:2]);vmax=base.max()
        axes[i,0].imshow(rgb);axes[i,0].set_title(id.split('/')[-1]+' '+r['class_name'])
        axes[i,1].imshow(mask,cmap='gray');axes[i,1].set_title('Ground truth')
        for j,(a,m,name) in enumerate([(0,base,'Baseline'),(3,pnq,'Synthetic PNQ')],2):
            axes[i,j].imshow(m,cmap='magma',vmin=0,vmax=vmax);score=z['image_scores'][a];tau=thresholds[r['class_name']]['image'][a]
            axes[i,j].set_title(f'{name}\nscore {score:.4f} / tau {tau:.4f}',fontsize=9)
        for ax in axes[i]:ax.axis('off')
    fig.suptitle('All PNQ image-decision changes plus lost component-hit sources (max 8).\nSame map color scale within each row; no scoring rescaling.',fontsize=11);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(output/'review_cases.png',dpi=130);plt.close(fig)
    (output/'review_cases.json').write_text(json.dumps({'source_ids':ids,'selection':'all PNQ decision changes then all lost component-hit sources, lexical order, cap8','type':'AI review preparation, not human annotation'},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True);p.add_argument('--output',required=True);p.add_argument('--run');p.add_argument('--render-only',action='store_true');a=p.parse_args()
    if not a.render_only:summarize(a.evaluation,a.output)
    if a.run:render(a.run,a.output)
