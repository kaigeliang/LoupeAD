"""Plot frozen rank-error replay results without selecting methods or thresholds."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(csv.DictReader(f))


def main(root):
    summary = {(r['scope'], r['method']): r for r in rows(root / 'summary.csv')}
    pairs = rows(root / 'paired_images.csv.gz')
    small = rows(root / 'small_component_changes.csv.gz')
    intervals = {(r['scope'], r['metric']): r for r in rows(root / 'paired_intervals.csv')}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    green, red = '#238a8d', '#ce624f'
    aa = [r for r in pairs if r['baseline'] == 'LoFusion' and r['candidate'] == 'HiFusion' and r['condition'] == 'clean']
    cc = Counter(r['transition'] for r in aa)
    vals = [cc['FP_to_TN'], cc['TN_to_FP'], cc['FN_to_TP'], cc['TP_to_FN']]
    axes[0].barh(range(4), vals, color=[green, red, green, red])
    axes[0].set_yticks(range(4), ['False alarms removed', 'New false alarms', 'Anomalies recovered', 'New misses'])
    for i, value in enumerate(vals):
        axes[0].text(value + .5, i, str(value), va='center', fontsize=10)
    axes[0].set_xlim(0, max(vals)*1.23)
    axes[0].invert_yaxis()
    axes[0].set_title('LoFusion to HiFusion: clean')
    axes[0].set_xlabel('Repeated image decisions across 3 seeds')
    conditions = ['clean', 'dim_070', 'bright_130', 'shift_12_m8']
    for metric, name, offset, color in [('fpr','FPR',-.11,red),('recall','Recall',.11,green)]:
        y = np.array([100*(float(summary[c,'HF_top'][metric])-float(summary[c,'HiFusion'][metric])) for c in conditions])
        lo = np.array([100*float(intervals[c,'macro_'+metric+'_delta']['lower']) for c in conditions])
        hi = np.array([100*float(intervals[c,'macro_'+metric+'_delta']['upper']) for c in conditions])
        axes[1].vlines(np.arange(4)+offset, lo, hi, color=color, linewidth=2)
        axes[1].plot(np.arange(4)+offset, y, 'o', color=color, label=name)
    axes[1].axhline(0, color='#777777', linewidth=.8)
    axes[1].set_xticks(range(4), ['Clean', 'Dim', 'Bright', 'Shift'])
    axes[1].set_ylabel('Top-only minus original HF (percentage points)')
    axes[1].set_title('One fixed top-only readout')
    axes[1].legend(frameon=False)
    candidate = [r for r in pairs if r['candidate'] == 'HF_top' and r['label'] == '1' and r['has_small'] == '1']
    losses = sum(r['transition'] == 'TP_to_FN' for r in candidate)
    recoveries = sum(r['transition'] == 'FN_to_TP' for r in candidate)
    comp_loss = sum(r['candidate'] == 'HF_top' and r['change'] == 'lost' for r in small)
    comp_recovery = sum(r['candidate'] == 'HF_top' and r['change'] == 'recovered' for r in small)
    x = np.arange(2)
    axes[2].bar(x-.18,[losses,comp_loss],.36,label='Newly lost',color=red)
    axes[2].bar(x+.18,[recoveries,comp_recovery],.36,label='Recovered',color=green)
    for xx, yy in zip(list(x-.18)+list(x+.18), [losses,comp_loss,recoveries,comp_recovery]):
        axes[2].text(xx, yy, str(yy), ha='center',va='bottom',fontsize=10)
    axes[2].set_xticks(x, ['Images with\nsmall defects','Image-gated\nsmall component hits'])
    axes[2].set_title('Small-defect costs cannot be netted away')
    axes[2].set_ylabel('Repeated judgments across seeds / conditions')
    axes[2].margins(y=.2)
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Frozen six-class VisA development replay: rank changes, real errors, and small defects',fontsize=13)
    fig.savefig(root / 'rank_error_tradeoffs.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    main(p.parse_args().root)
