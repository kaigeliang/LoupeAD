"""Post-evaluation presentation only; never changes scores, masks or gates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ARMS=['space','same_aug','aug_kd','rtc']
NAMES=['SPACE (reimpl.)','Same augmentation','Augmented KD','Residual consistency']
COLORS=['#465465','#db9435','#795bb0','#168f9c']
CONDITIONS=['clean','dim','bright','rot_p12','rot_m12','blur','combined']


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    root=Path(args.out);dest=root/'evaluation';summary=json.loads((dest/'summary.json').read_text())
    assert summary['status']=='COMPLETE'
    changes=json.loads((dest/'changes.json').read_text())
    predictions=json.loads((root/'predictions.json').read_text())
    auc={}
    for arm in ARMS:
        auc[arm]={}
        for cls in ['capsules','cashew']:
            auc[arm][cls]={}
            for condition in CONDITIONS:
                rr=[r for r in predictions if r['arm']==arm and r['class_name']==cls and r['condition']==condition]
                pos=np.array([r['score'] for r in rr if r['label']==1])
                neg=np.array([r['score'] for r in rr if r['label']==0])
                auc[arm][cls][condition]=float(((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])).mean())
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,constrained_layout=True)
    x=np.arange(7);width=.19
    for ax,metric,title in zip(axes,['FP','FN'],['Normal-image false positives (64 sources per condition)',
                                             'Anomalous-image misses (64 sources per condition)']):
        for k,arm in enumerate(ARMS):
            values=[summary['metrics'][arm]['pooled'][c]['total'][metric] for c in CONDITIONS]
            ax.bar(x+(k-1.5)*width,values,width,color=COLORS[k],label=NAMES[k])
        ax.set_title(title,loc='left');ax.set_ylabel('Count');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    axes[0].legend(ncol=4,fontsize=9,loc='upper left',bbox_to_anchor=(0,1.23))
    axes[-1].set_xticks(x,['Clean','Dim','Bright','Rotate +12°','Rotate -12°','Blur','Combined'])
    fig.suptitle('SPACE short few-shot pilot — fixed clean thresholds',fontweight='bold')
    fig.savefig(dest/'fp_fn_conditions.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,condition,title in zip(axes,['clean','perturbed'],['Clean (64 normal + 64 anomaly)',
                                                                        'Six shifts pooled (384 + 384 observations)']):
        for arm,name,color in zip(ARMS,NAMES,COLORS):
            m=summary['metrics'][arm]['pooled'][condition]['total']
            ax.scatter(m['FP'],m['FN'],color=color,s=90,label=name)
            ax.annotate(f"{m['FP']}, {m['FN']}",(m['FP'],m['FN']),xytext=(5,6),textcoords='offset points',fontsize=9)
        ax.set_title(title,fontsize=11);ax.set_xlabel('False positives ↓');ax.set_ylabel('Misses ↓');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8,loc='best');fig.savefig(dest/'fp_fn_tradeoff.png',dpi=170);plt.close(fig)
    costs={};training_actual=0
    for cls in ['capsules','cashew']:
        warm=json.loads((root/cls/'warmup'/'receipt.json').read_text());training_actual+=warm['seconds']
        costs[cls]={'warmup':warm,'arms':{}}
        for arm in ARMS:
            r=json.loads((root/cls/arm/'receipt.json').read_text());training_actual+=r['seconds']
            costs[cls]['arms'][arm]={'training':r,'prediction_including_io':json.loads((root/cls/arm/'predictions'/'cost.json').read_text())}
    receipt={'unique_training_seconds':training_actual,'actual_optimizer_steps':50000,
             'equivalent_standalone_steps':80000,'costs':costs,
             'changes_by_control_kind':dict(Counter(r['control']+'/'+r['kind'] for r in changes)),
             'rescue_support':dict(Counter(r['control']+'/'+r['support'] for r in changes if r['kind']=='rescue')),
             'secondary_descriptive_image_AUROC':auc,
             'AUROC_role':'Post-seal baseline sanity description only; not selection or a new success gate.',
             'note':'Prediction time includes map compression and I/O; not isolated model latency. No accuracy tuning.'}
    (dest/'presentation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':'COMPLETE_POSTPROCESS','training_seconds':training_actual}))


if __name__=='__main__':main()
