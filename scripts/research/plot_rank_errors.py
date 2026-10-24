"""Plot frozen rank-error replay results without selecting methods or thresholds."""
import argparse
import csv
import gzip
import hashlib
import json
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
    axes[1].set_title('One fixed top-only readout\n95% paired bootstrap intervals')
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
    class_changes, examples = [], []
    comparisons = sorted({(r['baseline'], r['candidate']) for r in pairs})
    for base, candidate in comparisons:
        for cls in sorted({r['class_name'] for r in pairs}):
            pp = [r for r in pairs if r['baseline'] == base and r['candidate'] == candidate and r['class_name'] == cls]
            counts = Counter(r['transition'] for r in pp)
            ss = [r for r in small if r['baseline'] == base and r['candidate'] == candidate and r['class_name'] == cls]
            class_changes.append(dict(baseline=base,candidate=candidate,class_name=cls,
                removed_FP=counts['FP_to_TN'],new_FP=counts['TN_to_FP'],recovered_anomaly=counts['FN_to_TP'],new_FN=counts['TP_to_FN'],
                new_small_image_FN=sum(r['has_small']=='1' and r['transition']=='TP_to_FN' for r in pp),
                lost_small_component_hits=sum(r['change']=='lost' for r in ss),recovered_small_component_hits=sum(r['change']=='recovered' for r in ss)))
            for transition in ['FP_to_TN','TN_to_FP','FN_to_TP','TP_to_FN']:
                eligible = sorted([r for r in pp if r['transition']==transition], key=lambda r:(conditions.index(r['condition']),r['image'],int(r['seed'])))
                if eligible:
                    examples.append(eligible[0])
    for filename, values in [('class_error_changes.csv',class_changes),('case_examples.csv',examples)]:
        with (root/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(values)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=dict(status='PRESENTATION_GENERATED',script_sha256=digest(Path(__file__)),
        source_sha256={n:digest(root/n) for n in ['summary.csv','paired_images.csv.gz','small_component_changes.csv.gz','paired_intervals.csv']},
        output_sha256={n:digest(root/n) for n in ['rank_error_tradeoffs.png','class_error_changes.csv','case_examples.csv']},
        example_rule='First condition in frozen order, then lexical image and seed; one per class/comparison/decision-flip type. Not performance-based candidate selection.',
        case_count=len(examples),class_rows=len(class_changes),visual_review='Pending live image inspection')
    (root/'presentation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    main(p.parse_args().root)
