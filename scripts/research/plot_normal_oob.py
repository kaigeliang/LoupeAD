#!/usr/bin/env python3
"""Plot recorded normal centres and analytic admissible domains; no images read."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite a figure')
    data = json.loads(args.diagnosis.read_text())
    assert data['status'] == 'PASS_ANALYTIC_REPLAY_ONLY'
    assert data['v2_method_status'] == 'NO_GO'
    domain = data['per_native_size_allowed_center']['1342x1118']
    transitions = data['affected_clean_to_shift_transitions']
    xl, xu = domain['x']['lower_canvas'], domain['x']['upper_canvas']
    yl, yu = domain['y']['lower_canvas'], domain['y']['upper_canvas']
    colors = {'032.JPG': '#bc5a22', '271.JPG': '#1565a2', '406.JPG': '#7b429d'}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.1), gridspec_kw={'width_ratios': [1.1, 1]})
    ax = axes[0]
    ax.add_patch(Rectangle((xl, yl), xu-xl, yu-yl, facecolor='#e6eff7', edgecolor='#527d9e', lw=1.5))
    ax.text((xl+xu)/2, 177, 'V2 admissible\ncentre domain', ha='center', va='center', color='#355970')
    for row in transitions:
        name = Path(row['image']).name
        clean, shift = row['clean_center'], row['shift_center']
        color = colors[name]
        ax.annotate('', xy=shift, xytext=clean, arrowprops={'arrowstyle': '->', 'color': color, 'lw': 1.6})
        ax.scatter(*clean, color=color, s=42, marker='o', zorder=3)
        ax.scatter(*shift, color=color, s=58, marker='^', zorder=3)
        ax.annotate(name[:3], clean, xytext=(-28, 8), textcoords='offset points', color=color, weight='bold')
    ax.set(xlim=(173, 278), ylim=(319, 143), xlabel='Centre x on 448 canvas', ylabel='Centre y on 448 canvas', title='A  Normal centres vs admissible region')
    ax.set_aspect('equal')
    ax.text(.02, .02, 'Circle: clean   Triangle: shifted', transform=ax.transAxes, fontsize=9)
    ref = next(row for row in transitions if row['image'].endswith('/271.JPG'))
    ax = axes[1]
    clean_x, actual_x = ref['clean_center'][0], ref['shift_center'][0]
    ideal_x = clean_x + ref['expected_delta_canvas'][0]
    ax.axvspan(247, xu, color='#e6eff7')
    ax.axvline(xu, color='#bc5a22', lw=1.5, linestyle='--', label=f'Upper bound {xu:.3f}')
    for y, x, marker, label in [(2, clean_x, 'o', 'Clean'), (1, ideal_x, 's', 'Ideal shifted'), (0, actual_x, '^', 'Recorded shifted')]:
        ax.scatter(x, y, color='#1565a2', marker=marker, s=65, zorder=3)
        ax.annotate(f'{x:.3f}', (x, y), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9)
    ax.annotate('', xy=(xu, 2), xytext=(clean_x, 2), arrowprops={'arrowstyle': '<->', 'color': '#355970'})
    ax.text((xu+clean_x)/2, 2.25, f'{xu-clean_x:.3f} px margin', ha='center', fontsize=9)
    ax.set(xlim=(247, 266), ylim=(-.5, 2.8), yticks=[0, 1, 2], yticklabels=['Recorded shifted', 'Ideal shifted', 'Clean'], xlabel='Centre x on 448 canvas', title='B  Reference 271: ideal shift still exits')
    ax.legend(loc='lower right', fontsize=8)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.suptitle('Larger fixed crop spacing limits translation tolerance', fontsize=14, weight='bold')
    fig.text(.5, .025, 'Frozen V2: 8 OOB observations / 496 rows, 3 unique normals. Recorded centres only; no new model inference. NO_GO retained.', ha='center', fontsize=8.5)
    fig.tight_layout(rect=(0, .055, 1, .94))
    fig.savefig(args.output, dpi=180, metadata={'Software': 'matplotlib; fixed normal OOB diagnosis'})
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
