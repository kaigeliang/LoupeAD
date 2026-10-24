"""Portable replay of gates and paired attribution; no model or GT-mask access."""
import csv
import json
import hashlib
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
B = ENTRY / 'static_fallback_v1'
ARM = 'MovingStaticFallback'

def read(p):
    return json.loads(p.read_text())

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def table(p, values):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)

def main():
    hashes = 0
    for folder, seal in [('scores', 'score_receipt.json'), ('evaluation', 'receipt.json')]:
        for name, expected in read(B / folder / seal)['artifacts'].items():
            assert sha(B / folder / name) == expected
            hashes += 1
    plan = read(B / 'plan.json')
    for group in ['source_sha256', 'input_sha256']:
        for name, expected in plan[group].items():
            assert sha(ROOT / name) == expected
            hashes += 1
    audit = read(B / 'audit/receipt.json')
    assert audit['source_sha256'] == sha(ROOT / 'scripts/static_fallback/audit.py')
    assert audit['evaluation_seal_sha256'] == sha(B / 'evaluation/receipt.json')
    assert audit['score_seal_sha256'] == sha(B / 'scores/score_receipt.json')
    receipt = read(B / 'evaluation/receipt.json')
    metrics = read(B / 'evaluation/metrics.json')
    def aggregate(arm, mode, key, condition=None):
        return mean(r[key] for r in metrics if r['arm'] == arm and r['mode'] == mode
                    and (condition is None or r['condition'] == condition))
    macro_checks = 0
    for arm, modes in receipt['macro'].items():
        for mode, values in modes.items():
            for key, value in values.items():
                assert abs(aggregate(arm, mode, key) - value) < 1e-12
                macro_checks += 1
    gate_checks = 0
    for g in receipt['gates']:
        mode = g.get('mode', 'independent')
        delta = aggregate(ARM, mode, g['metric'], g.get('condition')) - aggregate(g['control'], mode, g['metric'], g.get('condition'))
        assert abs(delta - g['delta']) < 1e-12
        passed = delta <= 1e-12 if g['metric'] == 'fpr' else delta >= -1e-12
        assert passed == g['PASS']
        gate_checks += 1
    components = rows(B / 'evaluation/components.csv')
    mechanism = rows(B / 'evaluation/mechanism.csv')
    for m in mechanism:
        selected = [r for r in components if (m['subset'] == 'all' or r['route'] == m['subset'])
                    and (m['seed'] == '0' or r['seed'] == m['seed'])]
        assert len(selected) == int(m['component_decisions'])
        for field, candidate, baseline in [
            ('delta_local_pro5_vs_MovingHi', 'local_pro5', 'MovingHi_local_pro5'),
            ('delta_local_pro5_vs_StaticHi', 'local_pro5', 'StaticHi_local_pro5'),
            ('delta_coverage_vs_MovingHi', 'coverage', 'MovingHi_coverage')]:
            assert abs(mean(float(r[candidate]) - float(r[baseline]) for r in selected) - float(m[field])) < 1e-12
    fallback = [m for m in mechanism if m['subset'] == 'static_fallback']
    mechanism_pass = all(float(m['delta_local_pro5_vs_MovingHi']) >= 0 for m in fallback) and any(m['seed'] == '0' and float(m['delta_local_pro5_vs_MovingHi']) > 0 for m in fallback)
    clear_fail = any(not g['PASS'] and not g['numerically_marginal'] for g in receipt['gates'])
    assert mechanism_pass and clear_fail and receipt['status'] == 'MECHANISM_ONLY_NO_GO'
    paired = rows(B / 'evaluation/paired_images.csv')
    switches = [r for r in paired if r['control'] == 'MovingHi' and r['change'] in ['rescued_FN', 'lost_TP', 'corrected_FP', 'introduced_FP']]
    assert len(switches) == 6 and all(r['route'] == 'moving' for r in switches)
    table(B / 'audit/changed_vs_moving.csv', switches)
    calibration = []
    for seed in [17, 29, 43]:
        old = read(ENTRY / f'moving_v1/run_results/parameters_s{seed}.json')['MovingHi']
        new = read(B / f'scores/parameters_s{seed}.json')
        assert new['whole_iqr'] == old['whole_iqr']
        for field in ['crop_iqr', 'threshold', 'pixel_threshold', 'top.median', 'top.iqr', 'max.median', 'max.iqr']:
            def value(p):
                for key in field.split('.'):
                    p = p[key]
                return p
            a, b = value(old), value(new)
            calibration.append(dict(seed=seed, parameter=field, MovingHi=a, candidate=b, relative_change=b/a-1))
    table(B / 'audit/calibration_changes.csv', calibration)
    save(B / 'decision.json', {
        'status': receipt['status'], 'evidence_class': 'OUR_EXPERIMENT', 'scope': 'chewinggum K4 three seeds four conditions; exposed development only',
        'mechanism': '264 rejected component decisions improve local PRO5 by 7.5489pp vs MovingHi; all three seeds positive. Not dataset AUPRO.',
        'global_protection': 'Failed: vs MovingHi rescued FN2, lost TP3, introduced FP1, corrected FP0; vs StaticHi lost TP5 with no rescued FN.',
        'calibration_attribution': 'All six MovingHi decision switches occur in accepted-moving rows. Two of fifty normal-fit rows use fallback; route selection precedes shared refitting, changing scales/readout for all rows. Seed43 crop IQR rises about14.06%; its three lost TPs are consistent with the recalibrated pipeline, not cropping away their defects. No isolated causal ablation performed.',
        'next_action': 'Stop this candidate; retain original moving NO_GO. Hand off controlled negative result and failure analysis for report review. Do not sweep thresholds, expand classes, or restart R from these results. If further method work is requested, freeze a separate normal-only readout/calibration hypothesis with controls before any evaluation.',
        'limits': ['No unseen confirmation or universal improvement', 'No deployment efficiency measurement; two reference banks required', 'Exact pixel oracle checks a fixed subset; histogram checks are numerical diagnostics, not statistical confidence intervals'],
        'execution_recovery': 'Attempt01 failed at receipt JSON serialization before evaluation. Attempt02 casts counts only; all9 pre-seal files byte-identical. Failed source/output/log retained.',
        'audit_recovery': 'First optional raw audit promoted crop arithmetic to float64 and exceeded2e-7. Correct audit preserves frozen mixed dtype; max replay3.55e-15, fully-float64 drift5.96e-7. Producer, evaluator and results were not changed.',
        'source_commit': read(B / 'scores/score_receipt.json')['source_commit'],
        'evaluation_receipt_sha256': sha(B / 'evaluation/receipt.json'), 'raw_audit_receipt_sha256': sha(B / 'audit/receipt.json')})
    save(B / 'audit/portable_receipt.json', dict(status='PASS', authenticated_hashes=hashes,
        macro_checks=macro_checks, gate_checks=gate_checks, mechanism_rows_checked=len(mechanism),
        component_decisions=len(components), paired_rows=len(paired), changed_vs_MovingHi=len(switches),
        source_sha256=sha(Path(__file__)), decision_sha256=sha(B / 'decision.json')))
    print(json.dumps(read(B / 'audit/portable_receipt.json'), indent=2))

if __name__ == '__main__':
    main()
