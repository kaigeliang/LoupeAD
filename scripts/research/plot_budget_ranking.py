"""Plot frozen budget-screen summary without recomputing or changing decisions."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--summary',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    s=json.loads(a.summary.read_text());a.output.mkdir(parents=True,exist_ok=True)
    keys=['free','20','40','60'];x=np.arange(4)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for mode,color,offset,label in [('deterministic','#225ea8',-.06,'Conservative conformal'),('smoothed','#d95f0e',.06,'Smoothed sensitivity')]:
        y=np.array([s['point'][mode][k]['tpr_gap']*100 for k in keys])
        ci=np.array([s['simultaneous_ci'][mode][k] for k in keys])*100
        axes[0].errorbar(x+offset,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='o-',color=color,capsize=4,label=label)
    axes[0].axhline(0,color='#444444',lw=1)
    axes[0].set_ylabel('TPR difference: AD minus AC (percentage points)')
    axes[0].set_title('No macro ordering reversal')
    axes[0].legend(loc='lower right',fontsize=9)
    for mode,style in [('deterministic','-'),('smoothed','--')]:
        for mi,method,color in [(0,'AD K4','#225ea8'),(1,'AC K0','#d95f0e')]:
            y=[s['point'][mode][k]['fpr'][mi]*100 for k in keys]
            axes[1].plot(x,y,style,marker='o',color=color,label=method+(' / smoothed' if mode=='smoothed' else ' / conservative'))
    axes[1].axhline(12,color='#ad3434',ls=':',label='Screen ceiling: 12%')
    axes[1].set_ylabel('Macro false-positive rate (%)')
    axes[1].set_title('Risk comparability gates not satisfied')
    axes[1].legend(loc='lower right',fontsize=8)
    for ax in axes:
        ax.set_xticks(x,['100-cal\nAD104 / AC100','B=20','B=40','B=60'])
        ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fixed normal-budget screen | six VisA classes | alpha=0.10',fontsize=14)
    fig.supxlabel('Intervals: 99.375% each, Bonferroni across 8 contrasts; conditional on fixed calibration pool/reference sets.\nDevelopment evidence only. Formal decision: INCONCLUSIVE_STOP.',fontsize=9)
    for ext in ('png','svg'):
        path=a.output/f'budget_screen.{ext}';assert not path.exists();fig.savefig(path,dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
