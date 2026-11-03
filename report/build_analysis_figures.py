"""Build publication figures and tables from verified saved-data audit receipts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent;G=P/'generated';B=P/'build';B.mkdir(exist_ok=True)
v=json.loads((G/'story_evidence_verification.json').read_text())
a=json.loads((G/'cached_alignment_evidence.json').read_text())
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(7.0,2.35),layout='constrained')
x=np.arange(4);rows=v['by_condition'];labels=['Clean','Dim','Bright','Shift']
gains=[r['gained_small_region_hits'] for r in rows];loss=[r['lost_small_region_hits'] for r in rows]
ax[0].bar(x-.17,gains,.34,label='Gained',color='#267f95');ax[0].bar(x+.17,[-n for n in loss],.34,label='Lost',color='#c8664b');ax[0].axhline(0,color='grey',lw=.7)
ax[0].set(xticks=x,xticklabels=labels,ylabel='Repeated small-region hits',title='(a) VisA: image-gated reporting');ax[0].set_ylim(-32,105);ax[0].legend(frameon=False,ncol=2,fontsize=8,loc='upper left')
for i,(g,l) in enumerate(zip(gains,loss)):ax[0].text(i-.17,g+2,str(g),ha='center',fontsize=8);ax[0].text(i+.17,-l-6,str(-l),ha='center',fontsize=8)
t=a['total'];names=['Any-hit','Coverage >50%'];vals=[t['any_always_01']-t['any_always_10'],t['half_always_01']-t['half_always_10']]
ax[1].bar(names,vals,color=['#267f95','#c8664b'],width=.5);ax[1].axhline(0,color='grey',lw=.7);ax[1].set(ylabel='Net original-region successes',title='(b) MVTec: always-output maps',ylim=(-10,16))
for i,n in enumerate(vals):ax[1].text(i,n+(1 if n>=0 else -2),f'{n:+}',ha='center')
fig.savefig(G/'analysis_overview.pdf');fig.savefig(B/'analysis_overview.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,2.6),layout='constrained');rows=a['by_class'];x=np.arange(len(rows))
for off,prefix,label,color in [(-.18,'any','Any-hit','#267f95'),(.18,'half','Coverage >50%','#c8664b')]:
 ax.bar(x+off,[r[f'{prefix}_always_01']-r[f'{prefix}_always_10'] for r in rows],width=.36,label=label,color=color)
ax.axhline(0,color='grey',lw=.7);ax.set(xticks=x,xticklabels=[r['class_name'].replace('_',' ') for r in rows],ylabel='Net region successes',title='All MVTec categories: no alignment → ECC; original regions, always-output')
plt.setp(ax.get_xticklabels(),rotation=35,ha='right',fontsize=8);ax.legend(frameon=False,ncol=2,fontsize=8)
fig.savefig(G/'analysis_classes.pdf');fig.savefig(B/'analysis_classes.png',dpi=160);plt.close(fig)
lines=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Criterion & Output & Old & New & Gained & Lost \\',r'\midrule']
for prefix,label in [('any','Any-hit'),('half',r'$>50\%$')]:
 for policy,pretty in [('always','Always'),('gated','Gated')]:
  c={k:t[f'{prefix}_{policy}_{k}'] for k in ['00','01','10','11']}
  lines.append(f"{label} & {pretty} & {c['10']+c['11']} & {c['01']+c['11']} & {c['01']} & {c['10']} "+r'\\')
lines += [r'\bottomrule',r'\end{tabular}'];(G/'analysis_alignment_table.tex').write_text('\n'.join(lines)+'\n')
print('Built 2 figures and paired region table from audit receipts.')

# Complete frozen modern-detector matrix, including counterevidence.
modern_path=P.parent/'research/outputs/modern_confirmation_v1/result.json'
if modern_path.exists():
 m=json.loads(modern_path.read_text())
 primary=[r for r in m['pairs'] if r['role']=='primary' or r['old']=='ac_common448']
 lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Comparison & $\Delta$AUC & $\Delta$Any & $\Delta$Half & FP +/-- \\',r'\midrule']
 for r in primary:
  label='AD s'+r['old'].split('_s')[-1] if r['role']=='primary' else 'AC geometry'
  delta=100*(r['macro']['image_auroc_new']-r['macro']['image_auroc_old']);t=r['total']
  lines.append(f"{label} & {delta:+.2f} & {r['net']['any_always']:+d} & {r['net']['half_always']:+d} & {t['normal_01']}/{t['normal_10']} "+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}'];(G/'analysis_modern_primary.tex').write_text('\n'.join(lines)+'\n')
 lines=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Track & Pair/seed & Any A & Half A & Any G & Half G \\',r'\midrule']
 for r in m['pairs']:
  if r['old']=='ac_common448':track='AC';pair='448--518'
  else:
   track='AD common' if 'common448' in r['old'] else 'AD native'
   old=r['old'].split('_k')[-1].split('_')[0];new=r['new'].split('_k')[-1].split('_')[0];seed=r['old'].split('_s')[-1]
   pair=f'{old}--{new}/{seed}'+('*' if r['role']=='primary' else '')
  n=r['net'];lines.append(f"{track} & {pair} & {n['any_always']:+d} & {n['half_always']:+d} & {n['any_gated']:+d} & {n['half_gated']:+d} "+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}'];(G/'analysis_modern_matrix.tex').write_text('\n'.join(lines)+'\n')
 print('Built complete modern matrix (22 pairs) and primary/cross-family table.')
