"""Plot audited normal rank stability; no detector-quality inference."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.audit.read_text())
    if report['status'] != 'PASS_SAVED_NORMAL_METHOD_RESULTS':
        raise ValueError('Only a completed independently audited matrix may be plotted')
    if a.output.exists():
        raise FileExistsError(a.output)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries = report['rank_controls']['arm_pair_comparisons']
    lookup = {(r['method'], r['comparison'], r['N'], r['readout']): r for r in summaries}
    groups = [
        [('nn_cos_stitch', 'Cosine NN', '#52616B'),
         ('nn_l2_stitch', 'L2 NN', '#2578A9'),
         ('ldknn_l2_selected', 'LDKNN: selected-bank density', '#C56B24'),
         ('ldknn_l2_parent', 'LDKNN: full-parent density', '#6D4C9A')],
        [('nn_l2_tokenmax', 'L2 token maximum', '#2578A9'),
         ('patchcore_eq7_l2_tokenmax', 'PatchCore Eq.7 adaptation', '#22866B')]]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True)
    for ax, methods, title in zip(axes, groups, ['Shared stitched-map readout', 'Matched raw-token readout']):
        for method, label, color in methods:
            rows = [lookup[method, 'diagonal_HH_LL', n, 'score'] for n in (32768, 65536, 131072)]
            if any(r['spearman']['mean'] is None or r['undefined_spearman_groups'] for r in rows):
                raise ValueError('Undefined rank correlation needs explicit alternate presentation')
            ax.plot([32, 64, 128], [r['spearman']['mean'] for r in rows], '-o', lw=2,
                    color=color, label=label, markersize=5)
        ax.set_title(title, fontsize=11, loc='left', pad=10)
        ax.set_xticks([32, 64, 128], ['32,768', '65,536', '131,072'])
        ax.set_xlabel('Distinct retrieval tokens')
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, fontsize=8, loc='best')
    axes[0].set_ylabel('Mean paired Spearman: HH vs LL')
    axes[0].set_ylim(0, 1.02)
    fig.suptitle('Normal-image rank stability under resampling', fontsize=14, x=.07, ha='left')
    fig.text(.07, .045,
        'Development normals only; 50 images/class, 6 classes, 3 reference seeds. Seeds reuse images.\n'
        'Separate per-arm normal calibration. Higher stability does not establish better defect detection.',
        fontsize=8, color='#555555', ha='left')
    fig.subplots_adjust(left=.07, right=.985, top=.83, bottom=.23, wspace=.13)
    fig.savefig(a.output, dpi=180, facecolor='white', metadata={'Description':
                'Audited normal-only diagnostic; audit SHA256 ' + hashlib.sha256(a.audit.read_bytes()).hexdigest()})
    plt.close(fig)
    print(json.dumps({'output': str(a.output), 'sha256': hashlib.sha256(a.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
