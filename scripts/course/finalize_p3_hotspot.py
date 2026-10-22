"""Audit existing D037 server evidence and copy small runtime evidence portably.

This standard-library-only command never evaluates a model or rewrites a frozen
input. It checks receipt chains, not the numerical algorithms themselves. Report,
case review, figures, gates and completion receipts deliberately remain outside
this audit so that visual review can continue independently.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
RUN = ROOT / 'runs/course_p3_hotspot_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
CONFIGS = ('ac_common448', 'ad_common448_k4_s17', 'ad_common448_k4_s29', 'ad_common448_k4_s43')
SPATIAL_SPLITS = ('primary', '00', '01', '02', '03')
SCALAR_SPLITS = tuple(f'{i:02}' for i in range(16))
METRICS = ('pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030')


class AuditError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as stream:
        return json.load(stream)


def relative(path):
    return str(Path(path).relative_to(ROOT))


def safe_path(base, name):
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts, f'Nonportable receipt path: {name}')
    result = base / path
    require(result.resolve().is_relative_to(base.resolve()), f'Path escapes audit scope: {name}')
    return result


def row_key(row):
    return tuple(row[name] for name in ('configuration', 'class_name', 'arm'))


class Audit:
    def __init__(self):
        self.inputs = {}
        self.receipts = {}

    def check(self, path, expected=None):
        path = Path(path)
        require(path.is_file(), f'Missing audit input: {path}')
        digest = sha(path)
        require(expected is None or digest == expected, f'SHA256 mismatch: {path}')
        key = relative(path)
        require(key not in self.inputs or self.inputs[key] == digest, f'Input changed during audit: {path}')
        self.inputs[key] = digest
        return digest

    def mapping(self, base, values):
        require(isinstance(values, dict) and values, f'Empty SHA mapping for {base}')
        for name, expected in values.items():
            self.check(safe_path(base, name), expected)

    def receipt(self, path, status):
        self.receipts[relative(path)] = self.check(path)
        value = read(path)
        require(value['status'] == status, f'Unexpected status {value["status"]}: {path}')
        return value

    def recheck(self):
        # A second byte-level pass prevents publishing a receipt for mixed
        # versions when another process changes an input during this audit.
        for name, digest in self.inputs.items():
            require(sha(ROOT / name) == digest, f'Input changed before audit publication: {name}')


def audit_scores(audit, protocol):
    score_parts = 0
    for split in SPATIAL_SPLITS:
        receipt = audit.receipt(OUT / f'score_receipts/{split}.json', 'SCORES_FROZEN_BEFORE_EVALUATION')
        require(receipt['split_id'] == split and receipt['records'] == 6240, f'Invalid score population: {split}')
        audit.check(OUT / f'scores/{split}.json.gz', receipt['scores_sha256'])
        audit.check(OUT / f'parameters/{split}.json', receipt['parameters_sha256'])
        audit.mapping(ROOT, receipt['parts_sha256'])
        require(len(receipt['parts_sha256']) == 4, f'Expected four score parts: {split}')
        for name in receipt['parts_sha256']:
            part = read(ROOT / name)
            require(part['protocol_sha256'] == audit.inputs[relative(OUT / 'execution_protocol.json')], f'Stale score part: {name}')
            require(part['split_id'] == split and part['configuration'] in CONFIGS, f'Score part identity: {name}')
        score_parts += len(receipt['parts_sha256'])
        if split == 'primary':
            audit.check(OUT / 'derived_inventory.json.gz', receipt['derived_inventory_sha256'])
        require(receipt['labels_used_for_fit_or_threshold'] is False and receipt['gt_masks_read'] == receipt['new_model_forward'] == 0,
                f'Invalid pre-evaluation scope: {split}')
    stability = audit.receipt(OUT / 'stability/score_receipt.json', 'SCORES_FROZEN_BEFORE_EVALUATION')
    require(tuple(stability['splits']) == SCALAR_SPLITS and stability['records_per_split'] == 6240, 'Incomplete scalar stability splits')
    require(set(stability['scores_sha256']) == set(stability['parameters_sha256']) == set(SCALAR_SPLITS), 'Incomplete stability hashes')
    for split in SCALAR_SPLITS:
        audit.check(OUT / f'stability/scores/{split}.json.gz', stability['scores_sha256'][split])
        audit.check(OUT / f'stability/parameters/{split}.json', stability['parameters_sha256'][split])
    require(stability['labels_used_for_fit_or_threshold'] is False and stability['gt_masks_read'] == stability['new_model_forward'] == 0,
            'Invalid stability score scope')
    return score_parts


def audit_pixels(audit):
    pixel = audit.receipt(OUT / 'pixel_verification.json', 'PASS')
    audit.mapping(OUT, pixel['files_sha256'])
    require(pixel['class_map_rows'] == pixel['exact_subsets'] == 72, 'Incomplete pixel matrix')
    require(pixel['hist_rows'] == 63 and pixel['exact_full_rows'] == 9, 'Unexpected mixed precision population')
    require(pixel['tolerance'] == .001 and all(v <= .001 for v in pixel['retained_histogram_max_errors'].values()), 'Retained histogram precision exceeds tolerance')
    paths = dict(execution_protocol_sha256=OUT / 'execution_protocol.json', score_receipt_sha256=OUT / 'score_receipts/primary.json',
                 evaluator_sha256=ROOT / 'scripts/course/evaluate_p3_hotspot_pixels.py', metric_kernel_sha256=ROOT / 'research/course/metrics.py',
                 source_inventory_sha256=OLD / 'source_inventory.json.gz', manifest_sha256=BASE / 'manifest.json')
    require(set(pixel['fingerprint']) == set(paths), 'Unknown pixel input fingerprint')
    for name, path in paths.items():
        audit.check(path, pixel['fingerprint'][name])
    precision_path = OUT / 'pixel_precision_protocol.json'
    precision_sha = audit.check(precision_path, pixel['precision_protocol_sha256'])
    precision = read(precision_path)
    audit.check(ROOT / 'scripts/course/resolve_p3_hotspot_pixel_precision.py', precision['resolver_sha256'])
    audit.check(paths['evaluator_sha256'], precision['frozen_evaluator_sha256'])
    require(precision['resolver_sha256'] == pixel['precision_resolver_sha256'], 'Resolver versions disagree')
    require(precision['original_input_fingerprint'] == pixel['fingerprint'], 'Precision input fingerprint differs')
    require(precision['tolerance_unchanged'] == .001, 'Precision tolerance changed')
    require(set(pixel['parts_sha256']) == set(CONFIGS), 'Incomplete original pixel parts')
    require(precision['original_part_sha256'] == pixel['parts_sha256'], 'Original pixel hashes disagree')
    parts, original_rows, evidence, issues = {}, {}, set(), []
    for cid in CONFIGS:
        path = RUN / f'pixel_parts/{cid}.json.gz'
        audit.check(path, pixel['parts_sha256'][cid])
        evidence.add(path)
        part = read(path)
        require(part['configuration'] == cid and part['fingerprint'] == pixel['fingerprint'], f'Stale pixel part: {cid}')
        require(part['status'] == pixel['original_part_status'][cid], f'Original part status changed: {cid}')
        require(part['status'] in ('PASS', 'BLOCKED_NUMERICAL_PRECISION'), f'Invalid original status: {cid}')
        require(len(part['class_arm_rows']) == len(part['oracle_checks']) == 18, f'Incomplete original part: {cid}')
        require((part['status'] == 'PASS') == (not part['precision_issues']), f'Original status/issues disagree: {cid}')
        parts[cid] = part
        issues.extend(part['precision_issues'])
        for row in part['class_arm_rows']:
            key = row_key(row)
            require(key not in original_rows, f'Duplicate original row: {key}')
            original_rows[key] = row
    require(issues == precision['original_failed_precision_issues'], 'Original precision issues not preserved')
    failed = {row_key(row): row for row in precision['failed_rows']}
    require(len(failed) == 9 and set(failed) == {row_key(row) for row in issues}, 'Repair target set differs from original failures')
    exact_files = pixel['exact_result_files_sha256']
    require(len(exact_files) == 18, 'Expected nine exact results and nine receipts')
    audit.mapping(ROOT, exact_files)
    expected_paths, exact_metrics = set(), {}
    for key, spec in failed.items():
        cid, cls, arm = key
        original = original_rows[key]
        require(canonical_sha(original) == spec['original_row_sha256'], f'Original row digest mismatch: {key}')
        result_path = RUN / f'pixel_exact_parts/{cid}/{cls}_{arm}.json'
        receipt_path = result_path.with_suffix('.receipt.json')
        expected_paths.update((relative(result_path), relative(receipt_path)))
        evidence.update((result_path, receipt_path))
        expected_input = dict(precision_protocol_sha256=precision_sha, original_part_sha256=pixel['parts_sha256'][cid],
                              original_row_sha256=spec['original_row_sha256'])
        result = audit.receipt(result_path, 'PASS_EXACT_FULL')
        receipt = audit.receipt(receipt_path, 'PASS_EXACT_FULL')
        require(result['input_sha256'] == receipt['input_sha256'] == expected_input, f'Exact input mismatch: {key}')
        require(row_key(result) == key and receipt['result_path'] == relative(result_path), f'Exact identity mismatch: {key}')
        require(receipt['result_file_sha256'] == exact_files[relative(result_path)], f'Exact receipt content hash: {key}')
        require(result['result_sha256'] == canonical_sha(result['exact_metrics']), f'Exact canonical result hash: {key}')
        require(result['no_new_model_forward'] and result['no_map_or_parameter_change'], f'Unexpected repair scope: {key}')
        for name in ('regions', 'anomaly_pixels', 'normal_pixels'):
            require(result['exact_metrics'][name] == original[name], f'Exact count mismatch: {key}/{name}')
        exact_metrics[key] = result['exact_metrics']
    require(set(exact_files) == expected_paths, 'Exact receipt file set has missing or extra entries')
    resolution = audit.receipt(OUT / 'pixel_precision_resolution.json', 'PASS_NUMERICAL_REPAIR')
    require(resolution['precision_protocol_sha256'] == precision_sha and resolution['original_parts_sha256'] == pixel['parts_sha256'], 'Resolution provenance mismatch')
    require(resolution['exact_result_files_sha256'] == exact_files, 'Resolution exact files mismatch')
    require(resolution['coverage_reused_from_original_frozen_parts'] and not any(resolution[k] for k in ('original_parts_modified', 'scores_maps_or_fits_modified', 'tolerance_changed')), 'Invalid numerical repair scope')
    with (OUT / 'pixel_per_class.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 72 and {row_key(row) for row in rows} == set(original_rows), 'Final pixel matrix identity mismatch')
    for row in rows:
        key = row_key(row)
        exact = key in failed
        require(row['metric_computation'] == ('exact_full' if exact else 'histogram'), f'Incorrect precision label: {key}')
        require(int(row['histogram_bins']) == (0 if exact else int(original_rows[key]['histogram_bins'])), f'Incorrect bin label: {key}')
        source = exact_metrics[key] if exact else original_rows[key]
        for metric in METRICS:
            require(float(row[metric]) == source[metric], f'Final metric does not match result: {key}/{metric}')
    return pixel, evidence


def audit_independent(audit):
    results = {}
    for name in ('portable_verification.json', 'map_formula_verification.json'):
        value = audit.receipt(OUT / name, 'PASS')
        audit.check(ROOT / 'scripts/course/verify_p3_hotspot.py', value['verifier_sha256'])
        audit.mapping(ROOT, value['input_sha256'])
        require(canonical_sha(value['result']) == value['result_sha256'], f'Canonical independent result mismatch: {name}')
        require(value['result']['new_model_forward'] == 0 and value['result']['gpu_used'] is False, f'Unexpected independent audit scope: {name}')
        results[name] = dict(receipt_sha256=audit.receipts[relative(OUT / name)], result_sha256=value['result_sha256'],
                             inputs_checked=len(value['input_sha256']))
    return results


def runtime_evidence():
    # This includes the failed first launch and later recovery. Nonzero historic
    # return codes are evidence, not grounds to rewrite those logs as successful.
    files = {p for p in RUN.iterdir() if p.is_file() and p.suffix in ('.json', '.log')
             and not any(word in p.name.lower() for word in ('server_audit', 'finalize'))}
    files.update(p for p in (RUN / 'logs').rglob('*') if p.is_file() and p.suffix in ('.json', '.log')
                 and not any(word in p.name.lower() for word in ('server_audit', 'finalize')))
    require(RUN / 'tests.log' in files and (RUN / 'tests.log').stat().st_size > 0, 'Missing original RUN/tests.log')
    for category in ('launch', 'recovery', 'precision'):
        require(any(category in p.name.lower() for p in files), f'Missing runtime {category} evidence')
    require(any(p.parent == RUN / 'logs' and p.suffix == '.log' for p in files), 'Missing pipeline step logs')
    archive = RUN / 'pixel_exact_parts/original_aggregate_verification.json'
    if archive.exists():
        files.add(archive)
    return files


def copy_evidence(audit, files):
    mapping = {}
    for source in sorted(files):
        digest = audit.check(source)
        # Content-addressed directories retain earlier audit copies when a log
        # gains entries; they never overwrite a previous evidence version.
        destination = OUT / 'audit/runtime' / digest / source.relative_to(RUN)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            require(sha(destination) == digest, f'Changed existing evidence copy: {destination}')
        else:
            temporary = destination.with_name(destination.name + '.tmp')
            shutil.copyfile(source, temporary)
            require(sha(temporary) == digest, f'Source changed while copying: {source}')
            os.replace(temporary, destination)
        mapping[relative(source)] = dict(source_sha256=digest, copy_path=str(destination.relative_to(OUT)),
                                        copy_sha256=sha(destination), bytes=source.stat().st_size)
    return mapping


def server_audit():
    audit = Audit()
    protocol_path = OUT / 'execution_protocol.json'
    audit.check(protocol_path)
    protocol = read(protocol_path)
    require(tuple(protocol['configs']) == CONFIGS and tuple(protocol['spatial_splits']) == SPATIAL_SPLITS and tuple(protocol['scalar_splits']) == SCALAR_SPLITS, 'Unexpected frozen experiment matrix')
    audit.mapping(ROOT, protocol['source_sha256'])
    source = audit.receipt(OUT / 'source_verification.json', 'PASS')
    require(source['source_sha256'] == protocol['source_sha256'], 'Source verifier/protocol hash mismatch')
    require(source['source_files_stat_unchanged'] == 12480 and source['derived_map_files_stat_unchanged'] == 6240 and source['fit_arrays_hashes_verified'] == 120, 'Incomplete source verification')
    require(source['new_model_forward'] == source['training_steps'] == 0 and source['gpu_used'] is False, 'Unexpected source verification scope')
    score_parts = audit_scores(audit, protocol)
    evaluations = {}
    for name, base, expected_rows in (('image_verification.json', OUT, 960), ('stability/verification.json', OUT / 'stability', 2304)):
        value = audit.receipt(OUT / name, 'VERIFIED')
        audit.mapping(ROOT, value['input_sha256'])
        audit.mapping(base, value['output_sha256'])
        require(value['class_arm_rows'] == expected_rows, f'Incomplete evaluation: {name}')
        evaluations[name] = dict(inputs_checked=len(value['input_sha256']), outputs_checked=len(value['output_sha256']))
    pixel, evidence = audit_pixels(audit)
    independent = audit_independent(audit)
    runtime = runtime_evidence()
    copies = copy_evidence(audit, evidence | runtime)
    audit.check(Path(__file__))
    audit.recheck()
    for entry in copies.values():
        require(sha(OUT / entry['copy_path']) == entry['source_sha256'], f'Changed copy before audit publication: {entry["copy_path"]}')
    result = dict(protocol_and_source='PASS', score_parts_checked=score_parts, evaluations=evaluations,
                  pixel_original_parts=4, pixel_exact_results=9, pixel_exact_receipts=9,
                  pixel_hist_rows=pixel['hist_rows'], pixel_exact_full_rows=pixel['exact_full_rows'],
                  original_pixel_part_status=pixel['original_part_status'],
                  original_failed_precision_max=pixel['original_failed_precision_max'],
                  retained_histogram_max_errors=pixel['retained_histogram_max_errors'],
                  independent_verifications=independent, runtime_files_copied=len(runtime), total_evidence_files_copied=len(copies))
    document = dict(status='PASS', version='p3-hotspot-server-audit-v1', created_utc=datetime.now(timezone.utc).isoformat(),
                    auditor_sha256=audit.inputs[relative(Path(__file__))], input_sha256=audit.inputs,
                    actual_receipt_sha256=audit.receipts, runtime_evidence=copies,
                    files_sha256={entry['copy_path']: entry['copy_sha256'] for entry in copies.values()},
                    result=result, result_sha256=canonical_sha(result),
                    result_hash_scope='Canonical sorted-key compact JSON result; receipt does not self-hash.',
                    scope='Existing server numeric artifacts, frozen source/receipt chains, original precision failures, full-exact repairs, and portable copies of original runtime evidence.',
                    not_in_scope=['visual review', 'case selections', 'report/README/discussion', 'gate assessment', 'completion receipt',
                                  'new model inference/training', 'new metric/oracle calculation', 'fresh full-map source verification'],
                    source_verification_note='Existing source PASS receipt is checked and hashed; run_p3_hotspot.py verify is a separate command, not invoked here.',
                    runtime_evidence_note='Preserves historic failure/recovery logs verbatim. Copied log presence does not assert every historical step succeeded.',
                    visual_review_status='OUTSIDE_AUDIT_SCOPE', new_model_forward=0, gpu_used=False, frozen_originals_modified=False)
    path = OUT / 'server_audit.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)
    print(json.dumps(dict(status='PASS', receipt=relative(path), receipt_sha256=sha(path), **result)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-audit', action='store_true', required=True)
    parser.parse_args()
    try:
        server_audit()
    except (AuditError, KeyError, OSError, ValueError) as error:
        print(f'SERVER_AUDIT_FAILED: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
