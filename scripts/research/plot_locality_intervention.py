"""Plot saved probe ratios; this is not a detector-performance figure."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path,output):
    assert not output.exists()
    e=json.loads(path.read_text())
    names=['Swap / 9x9','Dim / 9x9','Swap / 17x17','Dim / 17x17']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={'width_ratios':[1,1.22]})
    plt.rcParams.update({'font.size':10})
    rows=e['remote_context_groups'];x=np.arange(4)
    ratios=np.array([r['late2_over_original'] for r in rows])
    ci=np.array([r['source_bootstrap_ratio_95'] for r in rows])
    ax.bar(x,ratios,color=['#cc5c45','#cc5c45','#a9a5a1','#cc5c45'],width=.62)
    ax.errorbar(x,ratios,yerr=np.stack([ratios-ci[:,0],ci[:,1]-ratios]),fmt='none',ecolor='#292929',capsize=4)
    ax.axhline(1,color='#333333',lw=1,label='Unchanged response')
    ax.axhline(.8,color='#267856',lw=1.4,ls='--',label='Required: <= 0.80')
    for i,v in enumerate(ratios):ax.text(i,v+.045,f'{v:.2f}x',ha='center',fontsize=10)
    ax.set_xticks(x,names,rotation=20,ha='right');ax.set_ylim(0,2.55)
    ax.set_ylabel('Late-two-block / original encoder')
    ax.set_title('Remote-context drift: 0 / 4 gates passed',loc='left',fontweight='bold')
    ax.legend(fontsize=8,loc='upper left',frameon=False)
    for offset,edit,color in [(-.13,'stripe','#376eaa'),(.13,'checker','#b27b20')]:
        group=[r for r in e['local_response_groups'] if r['edit']==edit]
        y=np.array([r['median_paired_retention'] for r in group]);interval=np.array([r['source_bootstrap_median_retention_95'] for r in group])
        bx.errorbar(np.arange(5)+offset,y,yerr=np.stack([y-interval[:,0],interval[:,1]-y]),fmt='o',capsize=4,color=color,label=edit.title())
    bx.axhline(1,color='#333333',lw=1)
    bx.axhline(.9,color='#267856',lw=1.4,ls='--',label='Median retention >= 0.90')
    bx.set_xticks(np.arange(5),['Original']+names,rotation=20,ha='right');bx.set_ylim(.82,1.48)
    bx.set_ylabel('Paired local-response retention')
    bx.set_title('Synthetic local response: 10 / 10 gates passed',loc='left',fontweight='bold')
    bx.legend(fontsize=8,frameon=False,loc='upper left')
    for axis in [ax,bx]:
        axis.spines[['top','right']].set_visible(False);axis.set_axisbelow(True);axis.grid(axis='y',alpha=.17)
    fig.suptitle('Local signals remain strong; remote-context stability does not improve',fontsize=14,fontweight='bold',y=.98)
    fig.text(.025,.02,'8 exposed candle normal sources; 95% source-bootstrap intervals. Synthetic probes only; no real-defect metrics.\n9x9 / 17x17 are input guard sizes; the attention island stays 9x9. All-layer isolation is an implementation control.',fontsize=8,color='#4a4a4a')
    fig.tight_layout(rect=[0,.11,1,.93]);fig.savefig(output,dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plot(a.evaluation,a.output)
