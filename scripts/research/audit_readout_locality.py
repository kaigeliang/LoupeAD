"""Pair existing development readout rows; no fitting or model inference."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/crossworktree_direction_audit_v1'
paths = [OUT / 'feature_readout_probe_result.json', OUT / 'feature_readout_transfer_result_20261102.json']
a, b = [json.loads(p.read_text())['rows'] for p in paths]
local = {(r['image'], r['arm']): r for r in a}
assert len(local) == len(a) == 3606
transfer = {(r['image'], r['group'], r['arm']): r for r in b}
assert len(transfer) == len(b)
summary = []
checks = 0
for category in sorted({r['category'] for r in a}):
    family = 'macaroni1+macaroni2' if category.startswith('macaroni') else 'pcb1+pcb2+pcb3+pcb4'
    for subset in ('all_anomalies', 'persistent_misses'):
        rs = [r for r in a if r['category'] == category and r['arm'] == 'unit_local_feature' and r['label'] and (subset == 'all_anomalies' or r['persistent_miss'])]
        paired = []
        for r in rs:
            xy = local[r['image'], 'xy_x2_y2_xy']
            global_ = local[r['image'], 'unit_global_mean_feature_repeated']
            tr = transfer[r['image'], family, 'unit_local']
            assert r['fold'] == xy['fold'] == global_['fold']
            assert r['positive_tokens'] == xy['positive_tokens'] == global_['positive_tokens']
            assert global_['token_auc'] == .5
            assert global_['token_ap'] == r['positive_tokens'] / 1024
            assert tr['category'] == category and tr['persistent_miss'] == r['persistent_miss']
            checks += 5
            paired.append((r, xy, global_, tr))
        summary.append(dict(category=category, subset=subset, n=len(rs),
            local_mean_ap=mean(v[0]['token_ap'] for v in paired),
            xy_mean_ap=mean(v[1]['token_ap'] for v in paired),
            constant_mean_ap=mean(v[2]['token_ap'] for v in paired),
            family_transfer_mean_ap=mean(v[3]['token_ap'] for v in paired),
            local_beats_xy=sum(v[0]['token_ap'] > v[1]['token_ap'] for v in paired),
            transfer_beats_xy=sum(v[3]['token_ap'] > v[1]['token_ap'] for v in paired),
            local_median_auc=median(v[0]['token_auc'] for v in paired),
            transfer_median_auc=median(v[3]['token_auc'] for v in paired)))
result = dict(status='EXISTING_DEVELOPMENT_EVIDENCE_REANALYSIS',
    inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), checks=checks,
    summaries=summary,
    finding='Within-image localization advantage cannot be explained by a spatially constant image score or the tested quadratic coordinate prior alone. Cross-family localization evidence is strongly asymmetric and weak on PCBs.',
    limits=['No new fit, encoder or GPU run; no independent confirmation.',
        'Token metrics compare defect and nondefect tokens within anomalous images; they do not establish defect-content causality. Contextual features may encode location-correlated artifacts.',
        'Training budgets differ between within-category folds and cross-family fits; paired differences do not isolate category shift causally.',
        'Normal-image rank costs use within-fold normal sets for local probes and whole-category normal sets for transfer; no direct FPR or cost comparison is made here.',
        'No new pass gate, no method GO, and no reversal of prior STOP results.'],
    next_action='Do not spend an experiment on removing a spatially constant offset as an explanation for within-image localization. Seek a specific spatial or defect-context mechanism and independent public controls before proposing another adaptation recipe.')
(OUT / 'readout_locality_evidence_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'checks': checks, 'paired_images': sum(r['n'] for r in summary if r['subset']=='all_anomalies'), 'status':result['status']}))
