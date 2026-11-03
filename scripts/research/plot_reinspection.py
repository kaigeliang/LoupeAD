"""Plot archived descriptive means; does not recompute decisions."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser();ap.add_argument('--summary',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
s=json.loads(a.summary.read_text());names=['none','random_25','margin_25','discrepancy_25','full']
labels=['Base','Random 25%','Margin 25%','Candidate 25%','Full second scale']
x=np.arange(5);fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for key,offset,color,label in [('recall',-.19,'#356b9a','Image recall'),('joint_small_hit_rate',.19,'#54a58e','Joint small-component hit rate')]:
    v=[100*s['metrics']['clean'][n][key] for n in names]
    bars=axes[0].bar(x+offset,v,.36,color=color,label=label)
    axes[0].bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
axes[0].set_ylim(0,100);axes[0].set_ylabel('Percent');axes[0].set_title('Clean: candidate gain is close to random')
axes[0].set_xticks(x,labels,rotation=18,ha='right');axes[0].legend(fontsize=8,loc='upper left',ncol=2)
v=[100*s['metrics']['bright_130'][n]['fpr'] for n in names]
bars=axes[1].bar(x,v,color=['#356b9a','#8c9ba8','#9267ad','#d8664b','#54a58e'])
axes[1].bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
limit=100*(s['metrics']['bright_130']['none']['fpr']+.02)
axes[1].axhline(limit,color='#a03939',linestyle='--',label='Base + 2pp protection limit')
axes[1].set_ylim(0,20);axes[1].set_ylabel('False-positive rate (%)');axes[1].set_title('Bright: candidate and margin exceed protection limit')
axes[1].set_xticks(x,labels,rotation=18,ha='right');axes[1].legend(fontsize=8)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.suptitle('Selective second-scale screen: TRADEOFF_STOP',fontsize=14)
fig.text(.5,.015,'Six exposed development classes; fixed reference seeds; about 24.8% routed. Means only; conditional contrast CIs in report.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.06,1,.94]);a.output.mkdir(parents=True,exist_ok=False)
fig.savefig(a.output/'reinspection_screen.png',dpi=180)
