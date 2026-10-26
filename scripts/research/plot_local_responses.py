"""Plot all preregistered descriptors and the fixed gate, without selecting them."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(study,gate_only=False):
    gate=study/'gate_results'; blob=study/'blob_comparison'; out=study/'figures'
    out.mkdir(exist_ok=True)
    prior=rows(gate/'prior_failure_observations.csv')
    summary={(r['scope'],r['method']):r for r in rows(gate/'summary.csv')}
    baseline=summary['all4','HiFusion']; candidate=summary['all4','HF_pixel_supported']
    fig,ax=plt.subplots(1,3,figsize=(14.5,4.4),constrained_layout=True)
    names=['Small GT hit','Only large GT hit','No GT hit','Pixel-empty']
    keys=['small_gt_hit','large_gt_hit_only','pixel_positive_no_gt_hit','pixel_empty']
    values=[sum(r['stratum']==k for r in prior) for k in keys]
    ax[0].barh(range(4),values,color=['#258a8c','#d6a452','#c96b56','#999999'])
    ax[0].set_yticks(range(4),names);ax[0].invert_yaxis();ax[0].set_xlim(0,max(values)*1.2)
    for i,v in enumerate(values):ax[0].text(v+2,i,str(v),va='center')
    ax[0].set_title('What was actually hit in the 64 images?')
    ax[0].set_xlabel('242 prior missed decisions (repeated seeds/conditions)')
    x=np.arange(3);width=.35
    before=[float(baseline[k])*100 for k in ['macro_fpr','macro_recall','small_image_recall']]
    after=[float(candidate[k])*100 for k in ['macro_fpr','macro_recall','small_image_recall']]
    ax[1].bar(x-width/2,before,width,color='#777777',label='Original HF')
    ax[1].bar(x+width/2,after,width,color='#407caa',label='Pixel-supported gate')
    for xx,v in zip(list(x-width/2)+list(x+width/2),before+after):ax[1].text(xx,v+.8,f'{v:.2f}',ha='center',fontsize=8)
    ax[1].set_xticks(x,['Macro FPR','Macro recall','Small-image recall\n(pooled)']);ax[1].set_ylabel('Percent; all four conditions')
    ax[1].set_ylim(0,105);ax[1].legend(frameon=False,fontsize=9);ax[1].set_title('Protecting localization is not enough')
    removed=int(baseline['FP'])-int(candidate['FP']);newfn=int(candidate['FN'])-int(baseline['FN'])
    smallfn=int(baseline['small_image_TP'])-int(candidate['small_image_TP'])
    gatelost=int(baseline['gated_small_hits'])-int(candidate['gated_small_hits'])
    vv=[removed,newfn,smallfn,gatelost]
    ax[2].barh(range(4),vv,color=['#258a8c','#c96b56','#d6a452','#407caa'])
    ax[2].set_yticks(range(4),['False alarms removed','New anomaly misses','New small-image misses','Lost reported small hits'])
    ax[2].invert_yaxis();ax[2].set_xlim(0,max(vv)*1.2)
    for i,v in enumerate(vv):ax[2].text(v+2,i,str(v),va='center')
    ax[2].set_xlabel('Repeated judgments');ax[2].set_title('Fixed gate: image recall still drops')
    for a in ax:a.spines[['top','right']].set_visible(False)
    fig.savefig(out/'gate_and_failure_decomposition.png',dpi=180);plt.close(fig)
    if gate_only:return
    contrasts=rows(blob/'feature_contrasts.csv')
    protocol=json.loads((study/'protocol.json').read_text())
    features=protocol['primary_diagnosis']['features'];classes=protocol['scope']['classes']
    labels=['Area','Area / image area','Bounding-box fill','Peak / pixel threshold','Mean excess / threshold',
            'Peak distance to image edge','Fraction within 14 px of edge','Peak-to-ring contrast',
            'W support fraction','H support fraction','L support fraction','W / (W + H) contribution']
    for defect_group,filename,title in [
        ('all_HF_positive_small','all_descriptor_contrasts.png','All matched-small regions'),
        ('failure242_small','selected_failures_descriptor_contrasts.png','Selected 242 failure observations'),
        ('failure64_all_HF_positive_small','failure64_descriptor_contrasts.png','All HF-positive small observations within 64 images')]:
        matrix=np.full((len(features),len(classes)),np.nan);counts=np.zeros(matrix.shape,int)
        for fi,f in enumerate(features):
            for ci,c in enumerate(classes):
                vv=[float(r['directional_auc']) for r in contrasts if r['seed']=='pooled' and r['defect_group']==defect_group
                    and r['class_name']==c and r['feature']==f and r['directional_auc']!='']
                if vv:matrix[fi,ci]=np.mean(vv)
                counts[fi,ci]=len(vv)
        fig,ax=plt.subplots(figsize=(10,8.5))
        fig.subplots_adjust(left=.28,right=.88,top=.88,bottom=.18)
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#eeeeee')
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set_xticks(range(len(classes)),classes,rotation=20,ha='right');ax.set_yticks(range(len(features)),labels)
        for f in range(len(features)):
            for c in range(len(classes)):
                value=matrix[f,c]
                ax.text(c,f,f'{value:.2f} ({counts[f,c]}/4)' if np.isfinite(value) else 'NA (0/4)',ha='center',va='center',fontsize=9,
                        color='white' if np.isfinite(value) and (value<.2 or value>.8) else '#222222')
        ax.set_title(title+' vs normal FP: fixed-direction descriptive AUC\nLarger feature predicts a small defect; values are never sign-flipped',fontsize=12)
        fig.colorbar(im,ax=ax,shrink=.8,label='AUC; 0.5 = no directional ordering')
        fig.text(.5,.005,'Per-image/seed blob medians; unweighted mean over available conditions (count/4).\nSelected development groups, correlated seeds, GT-overlap selection; not detector performance.',ha='center',fontsize=9)
        fig.savefig(out/filename,dpi=180,bbox_inches='tight');plt.close(fig)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=dict(status='FIGURES_GENERATED',script_sha256=digest(Path(__file__)),
        source_sha256={str(p.relative_to(study)):digest(p) for p in [gate/'prior_failure_observations.csv',gate/'summary.csv',blob/'feature_contrasts.csv',study/'protocol.json']},
        output_sha256={p.name:digest(p) for p in sorted(out.glob('*.png'))},
        feature_selection=False,method_selection=False,visual_review='Recorded separately in delivery_audit.json after live inspection')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('--gate-only',action='store_true',help='Preview the gate plot before blob extraction is complete')
    a=p.parse_args();main(a.study.resolve(),a.gate_only)
