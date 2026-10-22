"""Report frozen D037 image/pixel results and deterministically selected cases.

This script does not score a new arm, select parameters, or edit old evidence.
Cases remain pending until a separate visual review records actual findings.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from research.course.p3_readout import CONFIGS, ARMS, METRICS

OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
RUN = ROOT / 'runs/course_p3_hotspot_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
RAW = ROOT / 'runs/course_p1p2_v1/predictions'
DATA = ROOT / 'data/visa_course/raw'
SPLITS = ('primary', '00', '01', '02', '03')
MAP_ARMS = ('M', 'C', 'H')
TOL = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def gzread(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def rows(path):
    opener = gzip.open if Path(path).suffix == '.gz' else open
    with opener(path, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temp, path)


def csvwrite(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    fields = list(dict.fromkeys(k for row in data for k in row))
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    os.replace(temp, path)


def check_inputs():
    protocol = read(OUT / 'execution_protocol.json')
    for name, digest in protocol['source_sha256'].items():
        assert sha(ROOT / name) == digest, ('Frozen input changed', name)
    assert read(OUT / 'source_verification.json')['status'] == 'PASS'
    for split in SPLITS:
        receipt = read(OUT / f'score_receipts/{split}.json')
        assert sha(OUT / f'scores/{split}.json.gz') == receipt['scores_sha256'], split
        assert sha(OUT / f'parameters/{split}.json') == receipt['parameters_sha256'], split
        if split == 'primary':
            assert sha(OUT / 'derived_inventory.json.gz') == receipt['derived_inventory_sha256']
    receipts = [('image_verification.json', 'VERIFIED', 'output_sha256'),
                ('pixel_verification.json', 'PASS', 'files_sha256')]
    for name, status, hashes in receipts:
        receipt = read(OUT / name)
        assert receipt['status'] == status, (name, receipt['status'])
        for file, digest in receipt[hashes].items():
            assert sha(OUT / file) == digest, file
    stability_receipt = read(OUT / 'stability/verification.json')
    assert stability_receipt['status'] == 'VERIFIED'
    for file, digest in stability_receipt['output_sha256'].items():
        assert sha(OUT / 'stability' / file) == digest, file
    source_paths = ['execution_protocol.json', 'source_verification.json', 'image_verification.json',
                    'pixel_verification.json', 'macro.json', 'per_class.csv', 'paired_deltas.csv',
                    'decision_changes.csv', 'pixel_macro.json', 'pixel_per_class.csv',
                    'pixel_components.csv.gz', 'pixel_prediction_details.csv.gz',
                    'stability/summary.json', 'scores/primary.json.gz', 'parameters/primary.json']
    source_paths += [f'cost/{split}.json' for split in SPLITS]
    return {path: sha(OUT / path) for path in source_paths}


def difference(candidate, baseline):
    return {metric: candidate[metric] - baseline[metric] for metric in METRICS}


def dominated_by(values, candidate, alternatives):
    result = []
    a = values[candidate]
    for arm in alternatives:
        b = values[arm]
        weak = b['image_auroc'] >= a['image_auroc'] - TOL and b['recall'] >= a['recall'] - TOL and b['fpr'] <= a['fpr'] + TOL
        strict = b['image_auroc'] > a['image_auroc'] + TOL or b['recall'] > a['recall'] + TOL or b['fpr'] < a['fpr'] - TOL
        if weak and strict:
            result.append(arm)
    return result


def assess_gates(macros, perclass, pixels, deltas):
    classes = list(read(BASE / 'manifest.json')['classes'])
    lookup = {(r['split_id'], r['configuration'], r['class_name'], r['arm']): r for r in perclass}
    gates = dict(status='PREDECLARED_ENGINEERING_ASSESSMENT', ac={}, ad={},
                 interpretation='Engineering gates are not significance tests or independent confirmation; primary split remains the main result.')
    cid = 'ac_common448'
    for arm in ('H', 'C'):
        evaluated = {}
        for split in SPLITS:
            values = macros[split][cid]
            delta_p, delta_b1 = difference(values[arm], values['P']), difference(values[arm], values['B1'])
            class_failures = [cls for cls in classes if float(lookup[split, cid, cls, arm]['fpr']) - float(lookup[split, cid, cls, 'B1']['fpr']) > .05 + TOL]
            simple = ('B2', 'B3', 'B4', 'C') if arm == 'H' else ('B2', 'B3', 'B4')
            dominated = dominated_by(values, arm, simple)
            checks = dict(auroc_gain_vs_P_ge_0_5pp=delta_p['image_auroc'] >= .005 - TOL,
                          recall_vs_P_nondecreasing=delta_p['recall'] >= -TOL,
                          fpr_vs_P_nonincreasing=delta_p['fpr'] <= TOL,
                          recall_gain_vs_B1_ge_5pp=delta_b1['recall'] >= .05 - TOL,
                          fpr_increase_vs_B1_le_1pp=delta_b1['fpr'] <= .01 + TOL,
                          auroc_change_vs_B1_ge_minus_0_5pp=delta_b1['image_auroc'] >= -.005 - TOL,
                          all_class_fpr_increases_vs_B1_le_5pp=not class_failures,
                          not_dominated_by_simple_control=not dominated)
            evaluated[split] = dict(engineering_target_met=bool(all(checks.values())), checks=checks,
                                    delta_vs_P=delta_p, delta_vs_B1=delta_b1,
                                    class_fpr_regressions_over_5pp=class_failures, dominated_by_simple_arms=dominated)
        pixel_delta = {metric: pixels[cid][arm][metric] - pixels[cid]['M'][metric]
                       for metric in ('pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030')}
        pixel_checks = dict(pixel_ap_gain_ge_1pp=pixel_delta['pixel_ap'] >= .01 - TOL,
                            aupro005_change_ge_minus_0_5pp=pixel_delta['aupro_005'] >= -.005 - TOL)
        auxiliary_passes = sum(evaluated[s]['engineering_target_met'] for s in SPLITS[1:])
        gates['ac'][arm] = dict(by_split=evaluated, primary_image_target_met=evaluated['primary']['engineering_target_met'],
                               auxiliary_image_target_met_count=auxiliary_passes,
                               split_robust_image_target_met=bool(evaluated['primary']['engineering_target_met'] and auxiliary_passes >= 3),
                               pixel_delta_vs_M=pixel_delta, pixel_numeric_checks=pixel_checks,
                               pixel_numeric_target_met=bool(all(pixel_checks.values())),
                               pixel_qualitative_review_status='PENDING_VISUAL_REVIEW',
                               pixel_claim_requires_review_of_lost_TP_and_small_defects=True)
        primary = macros['primary']
        per_seed = {seed: difference(primary[seed][arm], primary[seed]['P']) for seed in CONFIGS[1:]}
        mean_delta = difference(primary['ad_k4_mean'][arm], primary['ad_k4_mean']['P'])
        recall_ci = next(r for r in deltas if r['configuration'] == 'ad_k4_mean' and r['arm'] == arm
                         and r['comparator'] == 'P' and r['metric'] == 'recall')
        ad_checks = dict(mean_fpr_nonincreasing=mean_delta['fpr'] <= TOL,
                         recall_ci95_low_positive=float(recall_ci['ci95_low']) > 0.,
                         all_three_seed_recall_deltas_nonnegative=all(d['recall'] >= -TOL for d in per_seed.values()))
        gates['ad'][arm] = dict(delta_vs_P=mean_delta, seed_delta_vs_P=per_seed,
                               recall_ci95=[float(recall_ci['ci95_low']), float(recall_ci['ci95_high'])],
                               checks=ad_checks, frozen_transfer_recall_criterion_met=bool(all(ad_checks.values())),
                               note='This criterion is separate from AUROC/pixel outcomes; all negative outcomes remain in tables.')
    gates['continuation'] = dict(any_arm_has_split_robust_ac_image_gain=any(gates['ac'][a]['split_robust_image_target_met'] for a in ('H', 'C')),
                                automatically_expand_scope=False,
                                next_action='Stop this fixed experiment after reporting; assess any next direction separately, without parameter search.')
    return gates


def component_summary(components):
    """Paired retained/lost local responses, separate original and448 regions."""
    lookup = {(r['configuration'], r['image'], r['resolution'], r['component_id'], r['arm']): r for r in components}
    groups = []
    for cid in CONFIGS:
        for resolution in ('original', '448'):
            for size in ('<=1patch', '<=4patches', '>4patches'):
                reference = [r for r in components if r['configuration'] == cid and r['resolution'] == resolution
                             and r['arm'] == 'M' and r['size_group'] == size]
                if not reference:
                    continue
                for arm in MAP_ARMS:
                    block = [lookup[cid, r['image'], resolution, r['component_id'], arm] for r in reference]
                    ref_cov = np.asarray([float(r['coverage']) for r in reference])
                    cov = np.asarray([float(r['coverage']) for r in block])
                    row = dict(configuration=cid, resolution=resolution, size_group=size, arm=arm,
                               components=len(block), mean_coverage=float(cov.mean()),
                               any_hit_fraction=float(np.mean(cov > 0)), coverage_ge_10pct_fraction=float(np.mean(cov >= .1)),
                               coverage_ge_50pct_fraction=float(np.mean(cov >= .5)),
                               mean_coverage_delta_vs_M=float(np.mean(cov - ref_cov)))
                    for name, threshold in (('any_hit', 0.), ('coverage_ge_10pct', .1), ('coverage_ge_50pct', .5)):
                        old = ref_cov > 0 if threshold == 0 else ref_cov >= threshold
                        new = cov > 0 if threshold == 0 else cov >= threshold
                        row[name + '_lost_vs_M'] = int((old & ~new).sum())
                        row[name + '_gained_vs_M'] = int((~old & new).sum())
                        row[name + '_retained_vs_M'] = int((old & new).sum())
                    groups.append(row)
    return groups


def summarize_cost():
    results = dict(protocol='Actual H implementation; 48 distinct test images/configuration,3 warmups and20 timed repeats/image; no disk or model time in microbenchmark.',
                   interpretation='Shared-host CPU warm microbenchmark measured during the fixed experiment with two CPU workers; not exclusive-machine latency or full model inference. Fit/I/O/write wall costs are separately reported. C has no separate microbenchmark.',
                   splits={}, primary_configurations={}, gpu_used=False, model_forward=0, training_steps=0)
    for split in SPLITS:
        cost = read(OUT / f'cost/{split}.json')
        results['splits'][split] = {}
        for cid, value in cost.items():
            timing = value['timing']
            results['splits'][split][cid] = dict(wall_seconds=value['wall_seconds'],
                spatial_fit_seconds=sum(r['fit_seconds'] for r in timing),
                load_hash_seconds=sum(r['load_hash_seconds'] for r in timing),
                spatial_readout_seconds=sum(r['spatial_readout_seconds'] for r in timing),
                save_hash_seconds=sum(r['save_hash_seconds'] for r in timing),
                peak_rss_mib=value['max_rss_kib_linux'] / 1024.)
            if split == 'primary':
                elapsed = [x for r in timing for x in r['candidate_only_cpu_ms']]
                assert len(elapsed) == 960, (cid, len(elapsed))
                results['primary_configurations'][cid] = dict(candidate_only_cpu_p50_ms=float(np.quantile(elapsed, .5)),
                    candidate_only_cpu_p95_ms=float(np.quantile(elapsed, .95)), measured_calls=len(elapsed),
                    distinct_images=48, p95_target_le_5ms=bool(np.quantile(elapsed, .95) <= 5.))
    results['derived_map_bytes'] = read(OUT / 'source_verification.json')['derived_map_bytes']
    results['derived_map_gib'] = results['derived_map_bytes'] / 1024 ** 3
    results['fit_parameter_array_bytes'] = sum((ROOT / p['fit_map_path']).stat().st_size
        for split in SPLITS for group in read(OUT / f'parameters/{split}.json').values() for p in group.values())
    return results


def select_cases(changes, scored, parameters, components):
    old_cases = read(OLD / 'selected_cases.json')['cases']
    assert len(old_cases) == 24
    selected = {}
    for case in old_cases:
        ident = case['configuration'], case['image']
        selected.setdefault(ident, dict(configuration=ident[0], class_name=case['class_name'], image=ident[1], selection_sources=[]))
        selected[ident]['selection_sources'].append(dict(source='D035_fixed24_recheck', comparator='B1', arm='P', change=case['change']))
        selected[ident]['prior_review_note'] = case.get('review_note', '')
        selected[ident]['old_M_100normal_max_original_component_coverage_context'] = case.get('max_original_component_coverage')
    for cid in CONFIGS:
        for arm in ('H', 'C'):
            for kind in ('rescued_FN', 'introduced_FP', 'lost_TP'):
                eligible = sorted((r for r in changes if r['configuration'] == cid and r['arm'] == arm and r['comparator'] == 'P'
                                   and r['change'] == kind), key=lambda r: r['image'])[:2]
                for case in eligible:
                    ident = cid, case['image']
                    selected.setdefault(ident, dict(configuration=cid, class_name=case['class_name'], image=case['image'], selection_sources=[]))
                    selected[ident]['selection_sources'].append(dict(source=f'D037_first2_{arm}_vs_P', comparator='P', arm=arm, change=kind))
    original_coverage = {}
    for r in components:
        if r['resolution'] == 'original':
            ident = r['configuration'], r['image'], r['arm']
            original_coverage[ident] = max(original_coverage.get(ident, 0.), float(r['coverage']))
    manifest = read(BASE / 'manifest.json')
    samples = {s['image']: s for s in manifest['samples']}
    for ident, case in selected.items():
        row = scored[ident]
        cls = case['class_name']
        case.update(label=samples[case['image']]['label'], scores=row['scores'], decisions=row['decisions'],
                    thresholds=parameters[ident[0]][cls]['thresholds'],
                    map_thresholds=parameters[ident[0]][cls]['map_thresholds'],
                    local_max=row['local_max'], local_C=row['local_C'], local_H=row['local_H'],
                    max_original_component_coverage_50normal={arm: original_coverage.get((*ident, arm), 0.) for arm in MAP_ARMS},
                    review_status='PENDING_VISUAL_REVIEW', review_note='')
    return sorted(selected.values(), key=lambda r: (r['configuration'], r['image']))


def make_case_figures(cases, pixel_rows):
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    source_inventory = gzread(OLD / 'source_inventory.json.gz')
    derived_inventory = gzread(OUT / 'derived_inventory.json.gz')
    ranges = {(r['configuration'], r['class_name'], r['arm']): (float(r['map_range_low']), float(r['map_range_high'])) for r in pixel_rows}
    samples = {s['image']: s for s in read(BASE / 'manifest.json')['samples']}
    folder = OUT / 'figures'
    folder.mkdir(exist_ok=True)
    outputs = []
    for cid in CONFIGS:
        group = [r for r in cases if r['configuration'] == cid]
        for page in range(math.ceil(len(group) / 6)):
            block = group[page * 6:(page + 1) * 6]
            fig, axes = plt.subplots(len(block), 6, figsize=(20, len(block) * 2.7 + .7), squeeze=False,
                                     gridspec_kw={'width_ratios': [1, 1, 1.1, 1.1, 1.1, 1.8]})
            for i, case in enumerate(block):
                sample = samples[case['image']]
                with Image.open(DATA / case['image']) as im:
                    rgb = np.asarray(im.convert('RGB').resize((448, 448), Image.Resampling.BICUBIC))
                if sample['mask']:
                    with Image.open(DATA / sample['mask']) as im:
                        gt = np.asarray(im.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
                else:
                    gt = np.zeros((448, 448), dtype=bool)
                suffix = Path(cid) / case['class_name'] / (key(case['image']) + '.npz')
                original_path, derived_path = RAW / suffix, RUN / 'maps' / suffix
                assert sha(original_path) == source_inventory[str(original_path.relative_to(ROOT))]['sha256']
                assert sha(derived_path) == derived_inventory[str(derived_path.relative_to(ROOT))]['sha256']
                with np.load(original_path, allow_pickle=False) as arrays:
                    maps = {'M': arrays['map'].astype(np.float64)}
                with np.load(derived_path, allow_pickle=False) as arrays:
                    maps.update(C=arrays['C'].copy(), H=arrays['H'].copy())
                axes[i, 0].imshow(rgb)
                axes[i, 0].set_title(case['class_name'] + '/' + Path(case['image']).name, fontsize=9)
                axes[i, 1].imshow(gt, cmap='gray', vmin=0, vmax=1)
                axes[i, 1].set_title('GT (' + ('anomaly' if case['label'] else 'normal') + ')', fontsize=9)
                for j, arm in enumerate(MAP_ARMS, start=2):
                    lo, hi = ranges[cid, case['class_name'], arm]
                    norm = colors.Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1.)
                    shown = axes[i, j].imshow(maps[arm], cmap='inferno', norm=norm)
                    if gt.any():
                        axes[i, j].contour(gt, levels=[.5], colors='cyan', linewidths=.4)
                    axes[i, j].set_title(f'{arm}: class range [{lo:.3g}, {hi:.3g}]', fontsize=8)
                    colorbar = fig.colorbar(shown, ax=axes[i, j], fraction=.035, pad=.015)
                    colorbar.ax.tick_params(labelsize=6)
                sources = '\n'.join(('old24 P/B1' if s['source'] == 'D035_fixed24_recheck' else f"new {s['arm']}/P") + ': ' + s['change'] for s in case['selection_sources'])
                text = sources + '\n'
                for arm in ('P', 'C', 'H'):
                    text += f"{arm}: {case['scores'][arm]:.4g} > {case['thresholds'][arm]:.4g}: {case['decisions'][arm]}\n"
                cov = case['max_original_component_coverage_50normal']
                text += 'max original GT coverage (50n):\n' + ', '.join(f'{a}={cov[a]:.3f}' for a in MAP_ARMS) + '\n'
                text += 'map tau: ' + ', '.join(f"{a}={case['map_thresholds'][a]:.3g}" for a in MAP_ARMS)
                if 'old_M_100normal_max_original_component_coverage_context' in case:
                    text += f"\nold M100n coverage (context): {case['old_M_100normal_max_original_component_coverage_context']:.3f}"
                axes[i, 5].text(.01, .98, text, va='top', fontsize=8, transform=axes[i, 5].transAxes)
                for ax in axes[i]:
                    ax.axis('off')
                case['figure_path'] = f'figures/{cid}_{page + 1:02d}.png'
                case['figure_row_1based'] = i + 1
                case['visualization'] = 'Continuous maps; per-class/arm full-test range shared across images. Different M/C/H color scales are explicitly shown; cyan is nearest448 GT boundary.'
                case['source_image_sha256'] = sha(DATA / case['image'])
            fig.suptitle(cid + f' | old24 + fixed H/P and C/P audit, page {page + 1} | no image gating; different scales', fontsize=12)
            fig.subplots_adjust(top=.95, bottom=.025, left=.015, right=.99, wspace=.2, hspace=.25)
            path = folder / f'{cid}_{page + 1:02d}.png'
            fig.savefig(path, dpi=135)
            plt.close(fig)
            outputs.append(path)
    return outputs


def make_tradeoff(macros):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'B1': '#777777', 'B2': '#8a9c33', 'B3': '#c6a13c', 'B4': '#9c6db3', 'P': '#3266ab', 'C': '#dc7e39', 'H': '#c74040'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, cid in zip(axes, ('ac_common448', 'ad_k4_mean')):
        values = macros['primary'][cid]
        for index, arm in enumerate(colors):
            value = values[arm]
            x, y = value['fpr'] * 100, value['recall'] * 100
            ax.scatter(x, y, color=colors[arm], s=55, marker='*' if arm == 'H' else 'o')
            ax.annotate(arm, (x, y), xytext=(5, 7 if index % 2 else -12), textcoords='offset points', fontsize=9)
        ax.set_title('AC' if cid.startswith('ac') else 'AD K4: mean of 3 seeds')
        ax.set_xlabel('Macro false-positive rate (%)')
        ax.set_ylabel('Macro recall (%)')
        ax.grid(alpha=.2)
        ax.margins(.2)
    fig.suptitle('Frozen primary split | lower FPR and higher recall are preferred', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'tradeoff.png', dpi=150)
    plt.close(fig)


def build_readme(macros, pixels, gates, changes, deltas, groups, cost, case_count):
    primary = macros['primary']
    h = gates['ac']['H']
    headline = ('AC主候选达到预设整图目标' if h['primary_image_target_met'] else 'AC主候选未达到预设整图目标')
    headline += '；' + ('通过辅助划分稳健性工程检查' if h['split_robust_image_target_met'] else '未通过原划分加至少3/4辅助划分的稳健性条件') + '。'
    text = ['# P3正常热点校正：固定缓存实验', '', '**' + headline + '**', '',
            '证据：OUR_EXPERIMENT。AC与AD K4三个seed、六类；16个正常划分诊断，原划分及4个固定辅助空间划分。所有结果来自已暴露的960张development benchmark，不是独立确认。', '',
            'C只减正常位置median；H再除正常位置IQR/共享尺度下限。两者仍使用原max融合和独立50-normal第49顺位阈值。原B0–P完整保留，不事后替换主假设。', '',
            '## 原划分整图结果', '', '| 配置 | Arm | I-AUROC % | I-AP % | FPR % | Recall % |', '|---|---|---:|---:|---:|---:|']
    for cid in ('ac_common448', 'ad_k4_mean'):
        for arm in (*ARMS, 'C', 'H'):
            value = primary[cid][arm]
            text.append('| ' + cid + ' | ' + arm + ' | ' + ' | '.join(f'{value[m] * 100:.2f}' for m in METRICS) + ' |')
    text += ['', 'B0为原100-normal阈值context；B1为同50-normal的原生score；B2/B3为max/top1%，B4为平均融合，P为首轮max融合。AD均值的seed SD及每个seed结果在macro.json；以上不以B0与新臂的差值作匹配归因。', '',
             '## 相对原P的收益与损失', '', '| 配置 | Arm | ΔAUROC pp | ΔRecall pp | ΔFPR pp | 救回FN / 丢失TP | 新增FP / 消除FP |', '|---|---|---:|---:|---:|---:|---:|']
    for cid in CONFIGS:
        for arm in ('C', 'H'):
            delta = difference(primary[cid][arm], primary[cid]['P'])
            count = {kind: sum(1 for r in changes if r['configuration'] == cid and r['arm'] == arm and r['comparator'] == 'P' and r['change'] == kind)
                     for kind in ('rescued_FN', 'lost_TP', 'introduced_FP', 'removed_FP')}
            text.append(f"| {cid} | {arm} | {delta['image_auroc'] * 100:+.2f} | {delta['recall'] * 100:+.2f} | {delta['fpr'] * 100:+.2f} | {count['rescued_FN']} / {count['lost_TP']} | {count['introduced_FP']} / {count['removed_FP']} |")
    text += ['', '## 配对区间与迁移', '', '| 配置 | Arm | 指标 | Δ vs P pp | 条件95%区间 pp |', '|---|---|---|---:|---|']
    for r in deltas:
        if r['comparator'] == 'P' and r['configuration'] in ('ac_common448', 'ad_k4_mean'):
            text.append(f"| {r['configuration']} | {r['arm']} | {r['metric']} | {float(r['delta']) * 100:+.2f} | [{float(r['ci95_low']) * 100:+.2f}, {float(r['ci95_high']) * 100:+.2f}] |")
    text += ['', '2000次按类及normal/anomaly分层的paired bootstrap；同图跨臂跨AD seed共用抽样。区间条件于固定fit/threshold和六类，不覆盖校准划分/方法选择偏差。', '']
    for arm in ('H', 'C'):
        a = gates['ad'][arm]
        text.append(f"- AD {arm}：跨seed召回判据{'达到' if a['frozen_transfer_recall_criterion_met'] else '未达到'}；三个seed的ΔRecall pp为 " + ', '.join(f"{a['seed_delta_vs_P'][cid]['recall'] * 100:+.2f}" for cid in CONFIGS[1:]) + '。同时保留AUROC、定位及误报变化。')
    text += ['', '## 定位结果：与原地图M分别比较', '', '| 配置 | 地图 | Pixel AUROC % | Pixel AP % | AUPRO@.05 % | AUPRO@.30 % | 背景像素FPR % |', '|---|---|---:|---:|---:|---:|---:|']
    for cid in ('ac_common448', 'ad_k4_mean'):
        for arm in MAP_ARMS:
            value = pixels[cid][arm]
            text.append('| ' + cid + ' | ' + arm + ' | ' + ' | '.join(f'{value[m] * 100:.2f}' for m in ('pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030', 'background_pixel_fpr')) + ' |')
    pv = read(OUT / 'pixel_verification.json')
    exact_rows = pv.get('exact_full_rows', 0)
    hist_rows = pv.get('hist_rows', pv['class_map_rows'] - exact_rows)
    precision_text = f"定位表逐行区分计算方式：{hist_rows}行保留通过核验的65536-bin histogram近似，{exact_rows}行使用全测试图/全448像素的exact tied-score排序；macro按这些明确标示的数值等权平均。保留histogram行的131072-bin最大差{pv['max_full_bin_doubling_abs_delta']:.6g}，exact子集最大误差{pv['max_exact_subset_abs_delta']:.6g}。"
    if exact_rows:
        failed = pv['original_failed_precision_max']
        precision_text += f"原失败行的分桶/子集最大误差分别为{failed['bin_doubling']:.6g}/{failed['exact_subset']:.6g}，它们仍作为失败记录保留，现已用全量exact结果替代；没有放宽0.001阈值或修改地图/分数/拟合。修复清单和来源SHA见pixel_precision_resolution.json，pixel_per_class.csv的metric_computation标明每行。"
    precision_text += '负值和大于1的地图保留；histogram数值范围只用于评价分桶，不参与方法拟合。'
    text += ['', precision_text, '',
             '背景像素FPR与component coverage对M/C/H均采用相同50-normal的map-max阈值；不使用image decision给地图清零。原图与nearest448区域分开，任何像素命中都是宽松覆盖标准。', '',
             '## 工程门槛和划分敏感性', '', '| Arm | AC原划分整图目标 | 辅助划分通过/4 | 整图稳健条件 | AC定位数值目标 | 原划分单类FPR退化>5pp | 被简单臂支配 |', '|---|---|---:|---|---|---|---|']
    for arm in ('H', 'C'):
        g = gates['ac'][arm]
        p = g['by_split']['primary']
        yn = lambda value: '达到' if value else '未达到'
        text.append(f"| {arm} | {yn(g['primary_image_target_met'])} | {g['auxiliary_image_target_met_count']} | {yn(g['split_robust_image_target_met'])} | {yn(g['pixel_numeric_target_met'])} | {', '.join(p['class_fpr_regressions_over_5pp']) or '无'} | {', '.join(p['dominated_by_simple_arms']) or '无'} |")
    text += ['', '整图目标为相对P AUROC≥+0.5pp、Recall不降、FPR不升；同时保留相对B1 Recall≥+5pp/FPR≤+1pp/AUROC≥−0.5pp，以及逐类误报门槛。定位数值目标为Pixel AP≥+1pp、AUPRO@.05≥−0.5pp，仍需结合小缺陷和丢失TP案例审查。C/H使用同一套门槛，辅助划分不能替换失败的原划分。', '']
    stability = read(OUT / 'stability/summary.json')['per_configuration']
    for cid in ('ac_common448', 'ad_k4_mean'):
        s = stability[cid]
        rr, ff = s['P_minus_B1_range']['recall'], s['P_minus_B1_range']['fpr']
        text.append(f"- 原标量P的16划分诊断，{cid}：原macro工程目标达到{s['original_engineering_gate_met_count']}/16；ΔRecall范围[{rr['minimum'] * 100:+.2f}, {rr['maximum'] * 100:+.2f}]pp，ΔFPR范围[{ff['minimum'] * 100:+.2f}, {ff['maximum'] * 100:+.2f}]pp。逐类退化另列于stability/summary.json。")
    text += ['', '这些重复划分复用同一批正常/测试图，不是独立重复，也不能据其范围生成独立确认或选择最佳split。', '',
             '## 小缺陷有效响应的保留', '', '| 配置 | 原图面积组 | 地图 | 区域数 | 任意命中 % | 平均覆盖 % | 相对M丢失命中 / 新增命中 |', '|---|---|---|---:|---:|---:|---:|']
    for r in groups:
        if r['resolution'] == 'original' and r['configuration'] == 'ac_common448':
            text.append(f"| {r['configuration']} | {r['size_group']} | {r['arm']} | {r['components']} | {r['any_hit_fraction'] * 100:.2f} | {r['mean_coverage'] * 100:.2f} | {r['any_hit_lost_vs_M']} / {r['any_hit_gained_vs_M']} |")
    text += ['', '全部AD seeds、448与原图区域、≥10%/≥50%覆盖及保留/丢失/新增计数在component_size_summary.csv。面积组使用等效448像素：≤196、(196,784]、>784，不把缩放后消失的小区域丢掉。', '',
             '## 成本与案例', '', '| 配置 | H读出p50 ms | H读出p95 ms | p95≤5ms |', '|---|---:|---:|---|']
    for cid, r in cost['primary_configurations'].items():
        text.append(f"| {cid} | {r['candidate_only_cpu_p50_ms']:.3f} | {r['candidate_only_cpu_p95_ms']:.3f} | {'是' if r['p95_target_le_5ms'] else '否'} |")
    text += ['', f"主派生缓存{cost['derived_map_gib']:.2f}GiB；fit/读取与hash/写入成本和内存另见cost_summary.json。本候选的模型forward、训练与GPU使用均为0；warm microbenchmark在两CPU worker实验期间测得，属于共享机器条件，不是独占机器或完整模型时延。", '',
             f'固定复查首轮24例，再分别取H相对P、C相对P的rescued FN/introduced FP/lost TP每配置前两张，按image ID排序并共同去重后{case_count}例。selected_cases.json保留每张图的全部选择来源及C/H标识；这只是增加简单对照的定性核验，不新增实验臂或改评分。当前等待agent实际视觉复核，不代表人工批准。图中各地图的色条范围不同且明确标示，不能仅按颜色强弱跨M/C/H比较。', '',
             '![FPR/Recall trade-off](tradeoff.png)', '',
             '## 完成范围与文件', '',
             '- per_class.csv、macro.json、paired_deltas.csv：全部主/辅助划分整图结果和主划分配对区间。',
             '- pixel_per_class.csv、pixel_macro.json、pixel_verification.json：已核验定位结果；按行标示histogram或exact_full，不能把混合macro称为全部exact或全部histogram。',
             '- pixel_precision_protocol.json、pixel_precision_resolution.json（若有）：数值修复协议、原失败误差及全量exact替代结果，不改变候选方法。',
             '- component_size_summary.csv、pixel_components.csv.gz：保留原图/448区域与小缺陷覆盖变化。',
             '- gate_assessment.json：预设门槛逐项值和单类失败，不把“无简单臂完全支配”当充分成功。',
             '- figures/、selected_cases.json：固定选择案例，待实际审查后才能标记reviewed。',
             '- source_verification.json、各score_receipts与执行协议：冻结评分、源缓存保护和无forward记录。', '',
             '本轮固定矩阵至此结束；不因分数未达标追加类别权重、alpha、pooling、K或GPU训练。通过的工程目标也只支持本开发集范围内的结论，未自动扩P1/其他K、独立确认、旧报告或Overleaf。']
    return '\n'.join(text) + '\n'


def main():
    reviewed = OUT / 'selected_cases.json'
    if reviewed.exists() and any(r.get('review_status') == 'VISUALLY_REVIEWED_BY_AGENT' for r in read(reviewed)['cases']):
        raise RuntimeError('Reviewed cases already exist; preserve review evidence rather than overwrite')
    input_hashes = check_inputs()
    macros, pixels = read(OUT / 'macro.json'), read(OUT / 'pixel_macro.json')
    perclass, deltas, changes = rows(OUT / 'per_class.csv'), rows(OUT / 'paired_deltas.csv'), rows(OUT / 'decision_changes.csv')
    components = rows(OUT / 'pixel_components.csv.gz')
    # Load this independent output as a schema/integrity check, though the
    # report derives region summaries from the matched component table.
    details = rows(OUT / 'pixel_prediction_details.csv.gz')
    assert len(details) == 4 * 960 * 3
    gates = assess_gates(macros, perclass, pixels, deltas)
    groups, cost = component_summary(components), summarize_cost()
    parameters = read(OUT / 'parameters/primary.json')
    scored = {(r['configuration'], r['image']): r for r in gzread(OUT / 'scores/primary.json.gz')}
    cases = select_cases(changes, scored, parameters, components)
    figures = make_case_figures(cases, rows(OUT / 'pixel_per_class.csv'))
    make_tradeoff(macros)
    write(OUT / 'gate_assessment.json', gates)
    csvwrite(OUT / 'component_size_summary.csv', groups)
    write(OUT / 'cost_summary.json', cost)
    write(OUT / 'selected_cases.json', dict(selection='Old fixed24 recheck plus first2 image-ID-sorted H-versus-P AND C-versus-P cases per configuration and rescued_FN/introduced_FP/lost_TP; jointly deduplicated with all selection_sources and explicit candidate arm.',
          cases=cases, review_status='PENDING_VISUAL_REVIEW',
          note='Development examples; VisA (Zou et al.,ECCV2022),CC BY4.0. Same50-normal map thresholds for M/C/H coverage; old100-normal coverage explicitly context-only.'))
    (OUT / 'README.md').write_text(build_readme(macros, pixels, gates, changes, deltas, groups, cost, len(cases)))
    outputs = ['gate_assessment.json', 'component_size_summary.csv', 'cost_summary.json', 'selected_cases.json', 'README.md', 'tradeoff.png']
    outputs += [str(p.relative_to(OUT)) for p in figures]
    write(OUT / 'report_receipt.json', dict(status='GENERATED_VISUAL_REVIEW_PENDING', script_sha256=sha(__file__),
          input_sha256=input_hashes, selected_cases=len(cases), old_cases_rechecked_selection=24,
          new_case_selection_arms=['H', 'C'], new_case_comparator='P',
          files_sha256={name: sha(OUT / name) for name in outputs},
          new_model_forward=0, parameters_changed=False))
    print(f'Hotspot report generated: {len(cases)} cases, {len(figures)} pages; visual review pending', flush=True)


if __name__ == '__main__':
    main()
