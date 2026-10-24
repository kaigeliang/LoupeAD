"""Expose mean improvements and uncertainty without hiding category regressions."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs/course_p3_decoupled_v1'
with (OUT/'macro.csv').open() as f:m=list(csv.DictReader(f))
with (OUT/'paired_intervals.csv').open() as f:ci=list(csv.DictReader(f))
conds=['clean','dim_070','bright_130','shift_12_m8'];labels=['Clean','Dim','Bright','Shift']
fig,axes=plt.subplots(1,4,figsize=(13,4.2));fig.set_facecolor('white')
for ax,k,title in zip(axes,['recall','fpr','joint_TP_rate','pixel_ap'],['Recall gain (pp)','FPR reduction (pp)','Joint-hit gain (pp)','Independent Pixel AP gain (pp)']):
    val=[];lo=[];hi=[]
    for c in conds:
        if k=='pixel_ap':
            a=next(r for r in m if r['condition']==c and r['arm']=='EA_split');b=next(r for r in m if r['condition']==c and r['arm']=='AD_P');v=(float(a[k])-float(b[k]))*100;l=h=v
        else:
            r=next(r for r in ci if r['condition']==c and r['metric']==k);v,l,h=[float(r[n])*100 for n in ['delta','low95','high95']]
            if k=='fpr':v,l,h=-v,-h,-l
        val.append(v);lo.append(v-l);hi.append(h-v)
    ax.barh(labels,val,color='#217a80',height=.5)
    if k!='pixel_ap':ax.errorbar(val,labels,xerr=[lo,hi],fmt='none',ecolor='#173e43',capsize=3)
    ax.axvline(0,color='#667085',linewidth=.8);ax.invert_yaxis();ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('EA split vs AD-P: positive macro estimates, incomplete protection',fontsize=15,x=.06,ha='left',y=.97)
fig.text(.06,.08,'Old-six exposed development. Error bars: 2,000 paired image-cluster bootstrap draws; not selection-adjusted.',fontsize=9)
fig.text(.06,.035,'23/72 class-seed-condition cells lose recall; worst: capsules bright, seed17, -18 pp. Pixel AP reuses the Amulti map.',fontsize=9,color='#963d31')
fig.subplots_adjust(top=.78,bottom=.24,left=.06,right=.98,wspace=.5);fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
