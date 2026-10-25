#!/usr/bin/env python3
"""Independent bounded audit of the ContextNormal normal-only CPU interface.

No production-core imports, test features, labels, fitting, models or GPU. The
protocol adapter below only accepts the frozen 24-image / 768-query preflight.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np

CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
ARMS = ("CenterNormal", "ContextNormal", "ShuffledPair")
QUERY_COORDS = (2, 11, 20, 29)
FORBIDDEN = {"label", "labels", "mask", "masks", "GT", "gt", "ground_truth", "anomaly_label"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def reject_labels(value):
    if isinstance(value, dict):
        require(not FORBIDDEN.intersection(value), "Forbidden label/GT field")
        for child in value.values():
            reject_labels(child)
    elif isinstance(value, list):
        for child in value:
            reject_labels(child)


def close(got, expected, label, atol=2e-6):
    require(isinstance(got, (int, float)) and not isinstance(got, bool), label + " is not numeric")
    require(math.isfinite(got) and math.isfinite(float(expected)), label + " nonfinite")
    require(abs(float(got) - float(expected)) <= atol, label + " differs")


def cell_list(query=False):
    domain = QUERY_COORDS if query else range(2, 30)
    return [(tile, row, col) for tile in range(4) for row in domain for col in domain]


def descriptors(grid, cells=None):
    """Independently assemble four clockwise rim means and original centers."""
    a = np.asarray(grid)
    require(a.shape == (4, 32, 32, 384) and a.dtype == np.float32, "Wrong H grid")
    require(np.isfinite(a).all(), "Nonfinite H payload")
    # Validate input vectors before any pooling, including unseen grid margins.
    norms = np.sqrt(np.sum(a.astype(np.float64) ** 2, axis=-1))
    require(np.all(np.abs(norms - 1) <= 2e-5), "Nonunit H token")
    cells = cell_list() if cells is None else [tuple(map(int, p)) for p in cells]
    center = np.empty((len(cells), 384), np.float32)
    context = np.empty((len(cells), 1536), np.float32)
    # Deliberately do not import the producer's sector/cell tables.
    rim = [[(-2, x) for x in (-2, -1, 0, 1)],
           [(y, 2) for y in (-2, -1, 0, 1)],
           [(2, x) for x in (-1, 0, 1, 2)],
           [(y, -2) for y in (-1, 0, 1, 2)]]
    require(len(set(p for side in rim for p in side)) == 16, "Auditor sector error")
    for i, (tile, row, col) in enumerate(cells):
        require(0 <= tile < 4 and 2 <= row < 30 and 2 <= col < 30, "Incomplete query ring")
        center[i] = a[tile, row, col]
        for side, offsets in enumerate(rim):
            values = np.stack([a[tile, row + dy, col + dx] for dy, dx in offsets])
            mean = np.sum(values, axis=0, dtype=np.float32) / np.float32(4)
            length = float(np.linalg.norm(mean.astype(np.float64)))
            require(math.isfinite(length) and length > 0, "Invalid context sector norm")
            context[i, side * 384:(side + 1) * 384] = (mean.astype(np.float64) / length).astype(np.float32) / np.float32(2)
    return {"cells": cells, "center": center, "context": context}


def sample_quantile(values):
    """Frozen nearest-rank q95, independent of NumPy's quantile defaults."""
    v = sorted(float(x) for x in values)
    require(v and all(math.isfinite(x) for x in v), "Empty/nonfinite quantile")
    return v[math.ceil(0.95 * len(v)) - 1]


def paired_image_quantiles(rows):
    require(len(rows) == 50, "Need all 50 images for calibration self-test")
    local = []
    for pairs in rows:
        require(pairs and all(len(p) == 2 and all(math.isfinite(x) for x in p) for p in pairs),
                "Joint finite C/R pairs required")
        local.append((sample_quantile(p[0] for p in pairs), sample_quantile(p[1] for p in pairs)))
    return tuple(sample_quantile(p[i] for p in local) for i in (0, 1))


def exclusion_ids(records, known_groups):
    """Graph closure over exact source hashes and declared source groups."""
    ids = [r["image_id"] for r in records]
    require(len(ids) == len(set(ids)), "Duplicate image identity")
    edges = {i: {i} for i in ids}
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            same_hash = a.get("source_image_file_sha256") and a.get("source_image_file_sha256") == b.get("source_image_file_sha256")
            same_group = a["image_id"] in known_groups and b["image_id"] in known_groups and known_groups[a["image_id"]] == known_groups[b["image_id"]]
            if same_hash or same_group:
                edges[a["image_id"]].add(b["image_id"])
                edges[b["image_id"]].add(a["image_id"])
    result = {}
    for image in sorted(ids):
        if image in result:
            continue
        reached, todo = set(), [image]
        while todo:
            item = todo.pop()
            if item not in reached:
                reached.add(item)
                todo.extend(edges[item] - reached)
        result.update({x: min(reached) for x in reached})
    return result


def permutation_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def generate_permutations(items):
    rng = np.random.Generator(np.random.PCG64(20261025))
    return {(cls, image): rng.permutation(n).astype(np.int64)
            for cls, image, n in sorted(items)}


def distance(a, b):
    return float(np.maximum(np.float32(0), np.float32(1) - np.dot(a, b)))


def match_queries(query, banks, arm, exclude_group, chunk=32):
    """Per-image argmin, then per-group argmin, then two distinct groups.

    Uses the frozen float32 GEMM precision, but independent descriptor, sorting
    and reduction code. Center distances never influence context donor choice.
    """
    require(arm in ARMS, "Unknown arm")
    by_query = [[] for _ in query["cells"]]
    for bank in sorted(banks, key=lambda x: x["image_id"]):
        if bank["group_id"] == exclude_group:
            continue
        vectors = "center" if arm == "CenterNormal" else "context"
        require(bank["cells"] == sorted(bank["cells"]), "Noncanonical donor cell order")
        for start in range(0, len(by_query), chunk):
            stop = min(len(by_query), start + chunk)
            distances = np.maximum(np.float32(0), np.float32(1) - query[vectors][start:stop] @ bank[vectors].T)
            require(np.isfinite(distances).all(), "Nonfinite distance computation")
            for offset in range(stop - start):
                j = start + offset
                v = distances[offset]
                selected_index = int(np.flatnonzero(v == v.min())[0])
                paired = int(bank["permutation"][selected_index]) if arm == "ShuffledPair" else selected_index
                tile, row, col = bank["cells"][selected_index]
                ct, cr, cc = bank["cells"][paired]
                selected = float(v[selected_index])
                rec = dict(image_id=bank["image_id"], group_id=bank["group_id"], tile=tile, row=row, col=col,
                           center_tile=ct, center_row=cr, center_col=cc,
                           selection_distance=selected,
                           d_ctx=(distance(query["context"][j], bank["context"][selected_index]) if arm == "CenterNormal" else selected),
                           d_ctr=(selected if arm == "CenterNormal" else distance(query["center"][j], bank["center"][paired])),
                           paired_center_valid=True)
                by_query[j].append(rec)
    output = []
    for options in by_query:
        order = sorted(options, key=lambda r: (r["selection_distance"], r["image_id"], r["tile"], r["row"], r["col"]))
        selected, groups = [], set()
        for row in order:
            if row["group_id"] not in groups:
                selected.append(row); groups.add(row["group_id"])
            if len(selected) == 2:
                break
        if len(selected) != 2:
            output.append(dict(valid=False, reason="fewer_than_two_donor_groups", C=None, R=None, donors=selected))
        else:
            output.append(dict(valid=True, reason="valid", C=max(x["d_ctx"] for x in selected),
                               R=max(x["d_ctr"] for x in selected), donors=selected))
    return output


def token_coordinates(width, height, cell):
    require(type(width) is int and type(height) is int and width > 0 and height > 0, "Invalid source dimensions")
    tile, row, col = cell
    require(0 <= tile < 4 and 0 <= row < 32 and 0 <= col < 32, "Invalid cell")
    cw, ch = round(4 * width / 7), round(4 * height / 7)
    x0 = (0, width - cw)[tile % 2]; y0 = (0, height - ch)[tile // 2]
    bbox = (x0, y0, x0 + cw, y0 + ch)
    canvas = tuple(round(v * 448 / (width if j % 2 == 0 else height)) for j, v in enumerate(bbox))
    native_xy = [x0 + (col + .5) * 14 * cw / 448 - .5,
                 y0 + (row + .5) * 14 * ch / 448 - .5]
    canvas_xy = [canvas[0] + (col + .5) * 14 * (canvas[2] - canvas[0]) / 448 - .5,
                 canvas[1] + (row + .5) * 14 * (canvas[3] - canvas[1]) / 448 - .5]
    return native_xy, canvas_xy


class Budget:
    def __init__(self, prior_seconds=0., limit=600.):
        require(0 <= prior_seconds < 1800 and 0 < limit <= 600, "Invalid audit/combined budget")
        self.start = time.monotonic()
        self.limit = min(limit, 1800 - prior_seconds)
        self.prior_seconds = prior_seconds
        self.observations = []

    def check(self, stage):
        elapsed = time.monotonic() - self.start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
        tasks = len(list(Path("/proc/self/task").iterdir())) if sys.platform.startswith("linux") else None
        require(elapsed <= self.limit, "Audit or combined wall budget exceeded")
        require(rss_bytes <= 2 * 1024 ** 3, "Audit RSS exceeded 2 GiB")
        require(tasks in (None, 1), "Audit not single-threaded")
        rec = dict(stage=stage, elapsed_seconds=elapsed, peak_rss_bytes=rss_bytes, linux_task_count=tasks)
        self.observations.append(rec)
        return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--expected-protocol-sha256', required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit_preflight(args.protocol, args.expected_protocol_sha256, args.result, args.output)


def checked_file(descriptor, verified):
    path = Path(descriptor['path'])
    require(path.is_file(), 'Missing bound input: ' + str(path))
    require(path.stat().st_size == descriptor['bytes'], 'Input byte count changed: ' + str(path))
    digest = sha(path)
    require(digest == descriptor['sha256'], 'Input hash changed: ' + str(path))
    verified[str(path)] = digest
    return path


def validate_population(p, bundle, plan, known):
    require(p['version'] == 'context-normal-cpu-interface-v1', 'Wrong protocol version')
    require(p['status'] == 'PREPARED_NOT_RUN', 'Unexpected source protocol status')
    require(p['query_count'] == 768 and p['query_cells'] == [list(c) for c in cell_list(True)], 'Query scope changed')
    require(p['arms'] == {'CenterNormal': 'center', 'ContextNormal': 'context', 'ShuffledPair': 'shuffled'}, 'Arm scope changed')
    require(p['shuffle']['generator'] == 'PCG64' and p['shuffle']['seed'] == 20261025, 'Shuffle changed')
    expected_sectors = [[[-2, x] for x in (-2, -1, 0, 1)], [[y, 2] for y in (-2, -1, 0, 1)],
                        [[2, x] for x in (-1, 0, 1, 2)], [[y, -2] for y in (-1, 0, 1, 2)]]
    require(p['sector_offsets'] == expected_sectors, 'Frozen context sectors changed')
    require(p['numeric']['comparison_atol'] == 2e-6 and p['numeric']['coordinate_atol'] == 1e-9, 'Tolerance changed')
    require(p['numeric']['query_chunk'] == 32, 'GEMM query chunk changed')
    limits = p['resources']
    require(limits['threads'] == 1 and 0 < limits['max_wall_seconds'] <= 1200 and
            limits['max_rss_bytes'] <= 2 * 1024**3 and limits['independent_audit_max_seconds'] <= 600 and
            limits['combined_max_wall_seconds'] <= 1800, 'Resource authorization expanded')
    require(all(p['prohibited'].get(k) is True for k in ('fit_q95', 'anomaly_features', 'GT', 'encoder', 'GPU',
                                                       'old_cache_mutation', 'automatic_failure_retry')), 'Prohibition changed')
    entries = {r['image_id']: r for r in bundle['images']}
    require(len(entries) == len(bundle['images']), 'Duplicate bundle image')
    require(bundle['source_binding_sha256'] == plan['source_binding_sha256'] and
            bundle['weight_sha256'] == plan['weight_sha256'], 'Producer/weight identity mismatch')
    fit_records, expected_selection, shuffle_population = [], [], []
    require(tuple(sorted(plan['groups'])) == CLASSES, 'Class set changed')
    for cls in CLASSES:
        ids = sorted(plan['groups'][cls]['normal_fit'])
        require(len(ids) == len(set(ids)) == 50, 'Incomplete/duplicate normal-fit cohort')
        require(not set(ids) & set(plan['groups'][cls]['normal_threshold']), 'Fit/threshold overlap')
        for i, image in enumerate(ids):
            entry = entries[image]
            require(entry['class_name'] == cls and entry['role'] == 'normal_fit' and entry['condition'] == 'clean', 'Wrong source role')
            require(all(entry.get(k) == v for k, v in plan['expected_images'][image].items()), 'Original feature role/source mismatch')
            fit_records.append(entry)
            shuffle_population.append(dict(class_name=cls, image_id=image, length=3136))
            if i < 4:
                expected_selection.append((cls, image, 'query' if i < 2 else 'donor'))
    require(p['shuffle_population'] == shuffle_population, 'Shuffle population/order changed')
    group_ids = exclusion_ids(fit_records, known)
    require(p['normal_fit_group_ids'] == group_ids, 'Known source group closure changed')
    selected = p['selected_images']
    require([(x['class_name'], x['image_id'], x['stage_role']) for x in selected] == expected_selection, '24-image predeclared subset changed')
    bundle_root = Path(p['metadata']['bundle']['path']).parent.resolve()
    for row in selected:
        original = entries[row['image_id']]
        require(row['source_role'] == 'normal_fit' and row['condition'] == 'clean', 'Selected non-fit/non-clean feature')
        require(row['group_id'] == group_ids[row['image_id']], 'Selected group mismatch')
        require(row['native_wh'] == original['native_wh'] and row['source_image_file_sha256'] == original['source_image_file_sha256'], 'Source RGB/dimensions mismatch')
        expected_h = dict(original['H']); expected_h['path'] = str((bundle_root / expected_h['path']).resolve())
        require(Path(expected_h['path']).is_relative_to(bundle_root), 'Feature escaped frozen cache')
        require(row['H'] == expected_h and row['H']['shape'] == [4, 32, 32, 384] and
                row['H']['dtype'] == 'float32' and row['H']['order'] == 'C', 'Selected H identity/layout mismatch')
    return selected, group_ids


def verify_geometry(row, geometry):
    require(geometry['image_id'] == row['image_id'] and geometry['native_wh'] == row['native_wh'], 'Geometry image/source mismatch')
    w, h = row['native_wh']; cw, ch = round(4*w/7), round(4*h/7)
    boxes = [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]
    canvas = [tuple(round(v*448/(w if i % 2 == 0 else h)) for i, v in enumerate(b)) for b in boxes]
    require(geometry['crop_order'] == ['TL', 'TR', 'BL', 'BR'], 'Crop order mismatch')
    require([tuple(b) for b in geometry['boxes_native_half_open']] == boxes and
            [tuple(b) for b in geometry['boxes_canvas_half_open']] == canvas, 'Native/rounded canvas crop mismatch')
    rotations = geometry['rotations']
    require(len(rotations) == 1 and rotations[0]['angle_degrees'] == 0, 'Unexpected query rotation')
    require(np.array_equal(rotations[0]['inverse_2x3'], [[1., 0., 0.], [0., 1., 0.]]), 'Nonidentity query rotation')


def compare_match(got, expected, arm):
    require(set(got) == {'valid', 'reason', 'ctx_used', 'C', 'R', 'donors'}, 'Unexpected arm record schema')
    require(got['valid'] is expected['valid'] and got['reason'] == expected['reason'], 'Arm validity differs')
    require(got['ctx_used'] is (arm != 'CenterNormal'), 'Context usage flag differs')
    require(len(got['donors']) == len(expected['donors']) == 2, 'Not exactly two donors')
    max_error = 0.
    for field in ('C', 'R'):
        close(got[field], expected[field], arm + ' ' + field)
        max_error = max(max_error, abs(got[field] - expected[field]))
    numeric = {'d_ctx', 'd_ctr', 'selection_distance'}
    for a, b in zip(got['donors'], expected['donors']):
        require(set(a) == set(b), 'Unexpected donor record schema')
        for field in b:
            if field in numeric:
                close(a[field], b[field], arm + ' donor ' + field)
                max_error = max(max_error, abs(a[field] - b[field]))
            else:
                require(type(a[field]) is type(b[field]) and a[field] == b[field], 'Exact donor identity/state differs: ' + field)
    return max_error


def audit_preflight(protocol_path, expected_protocol_sha, result_root, output):
    protocol_path, result_root, output = map(Path, (protocol_path, result_root, output))
    require(not output.exists() and output.parent.is_dir(), 'Audit output must be a new file in an existing directory')
    require(sha(protocol_path) == expected_protocol_sha, 'Trusted protocol SHA mismatch')
    p = read(protocol_path)
    require(not output.resolve().is_relative_to(Path(p['metadata']['bundle']['path']).parent.resolve()), 'Audit output inside frozen input cache')
    require(sys.platform.startswith('linux'), 'Real normal audit requires Linux resource guards')
    receipt = read(result_root/'receipt.json')
    require(receipt['status'] == 'PASS_NORMAL_CPU_INTERFACE_ONLY' and receipt['protocol_sha256'] == expected_protocol_sha, 'Producer receipt/protocol mismatch')
    require(receipt['q95_fitted'] is False and receipt['candidate_predictions'] is False and
            all(receipt[k] == 0 for k in ('anomaly_features_read', 'new_encoder_forwards', 'new_gpu_jobs', 'real_hf_maps_read')), 'Forbidden producer work')
    require(receipt['real_checks'] == ['normal_H_payloads', '768fixednormalcenter_matches', 'normal_token_coordinates'] and
            receipt['synthetic_only_checks'] == ['HF_witness_mapping', 'binary_veto_gate'], 'Interface qualification scope changed')
    require(receipt['query_records'] == 768 and receipt['arm_records'] == 2304 and receipt['selected_normal_files'] == 24, 'Producer population mismatch')
    require(0 <= receipt['elapsed_seconds'] <= p['resources']['max_wall_seconds'], 'Producer wall budget exceeded')
    budget = Budget(receipt['elapsed_seconds'], min(600, p['resources']['independent_audit_max_seconds']))
    cap = 2 * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    def timeout(*_):
        raise TimeoutError('Independent CPU audit wall cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(max(1, math.ceil(budget.limit)))
    verified, queries_checked, max_error = {}, 0, 0.
    result = dict(status='FAILED_INDEPENDENT_NORMAL_CPU_AUDIT', protocol_sha256=expected_protocol_sha,
                  auditor_sha256=sha(__file__), producer_receipt_sha256=sha(result_root/'receipt.json'),
                  normal_only=True, anomaly_features_read=0, q95_fitted=False, candidate_predictions=False,
                  new_encoder_forwards=0, new_gpu_jobs=0, real_hf_maps_read=0)
    try:
        budget.check('startup')
        required_meta = {'plan', 'bundle', 'token_geometry', 'recipe_H', 'export_receipt', 'geometry_source', 'design'}
        require(required_meta <= set(p['metadata']) <= required_meta | {'known_groups'}, 'Unexpected metadata input')
        require(set(p['source_code']) == {'core', 'preflight'}, 'Unexpected producer source inputs')
        for desc in list(p['metadata'].values()) + list(p['source_code'].values()):
            checked_file(desc, verified)
        require(receipt['source_code_sha256'] == {k: v['sha256'] for k, v in p['source_code'].items()}, 'Producer source chain mismatch')
        observations = receipt['thread_observations']
        require(observations and observations[0]['stage'] == 'startup' and observations[-1]['stage'] == 'complete', 'Incomplete producer runtime observations')
        require(all(x['actual_linux_threads'] == 1 and x['peak_rss_bytes'] <= cap and
                    x['elapsed_seconds'] <= receipt['elapsed_seconds'] for x in observations), 'Producer runtime limit violation')
        require(receipt['peak_rss_bytes'] <= cap, 'Producer RSS cap exceeded')
        bundle = read(p['metadata']['bundle']['path']); plan = read(p['metadata']['plan']['path'])
        known = read(p['metadata']['known_groups']['path']) if 'known_groups' in p['metadata'] else {}
        selected, groups = validate_population(p, bundle, plan, known)
        geometry_rows = read(p['metadata']['token_geometry']['path'])['images']
        geometries = {x['image_id']: x for x in geometry_rows}
        require(len(geometries) == len(geometry_rows), 'Duplicate geometry record')
        for row in selected:
            verify_geometry(row, geometries[row['image_id']])
        require(set(receipt['output_sha256']) == {'query_records.json.gz', 'permutations.json.gz'}, 'Unexpected preflight outputs')
        for name, digest in receipt['output_sha256'].items():
            require(sha(result_root/name) == digest, 'Output hash mismatch: ' + name)
        rows = read(result_root/'query_records.json.gz'); reject_labels(rows)
        expected_keys = [(x['class_name'], x['image_id'], *c) for x in selected if x['stage_role'] == 'query' for c in cell_list(True)]
        actual_keys = [(x['class_name'], x['image_id'], x['tile'], x['row'], x['col']) for x in rows]
        require(actual_keys == expected_keys and len(set(actual_keys)) == 768, 'Output query identity/order mismatch')
        lookup = dict(zip(actual_keys, rows))
        permutations = generate_permutations([(x['class_name'], x['image_id'], x['length']) for x in p['shuffle_population']])
        stored = read(result_root/'permutations.json.gz')
        require(stored['generator'] == 'PCG64' and stored['seed'] == 20261025 and stored['payload_dtype'] == '<i8', 'Shuffle declaration mismatch')
        require(stored['canonical_cells'] == [list(c) for c in cell_list()], 'Shuffle token ordering mismatch')
        require([(x['class_name'], x['image_id']) for x in stored['images']] == list(permutations), 'Shuffle identity/order mismatch')
        for entry in stored['images']:
            key = entry['class_name'], entry['image_id']
            require(entry['permutation'] == permutations[key].tolist() and
                    entry['payload_sha256'] == permutation_digest(permutations[key]), 'Shuffle payload/digest differs')
        del stored
        budget.check('identity_and_permutations')
        def load(entry, query=False):
            path = checked_file(entry['H'], verified)
            a = np.load(path, mmap_mode='r', allow_pickle=False, max_header_size=16384)
            require(a.shape == (4, 32, 32, 384) and a.dtype == np.float32 and a.flags.c_contiguous, 'H array layout mismatch')
            require(hashlib.sha256(a.tobytes(order='C')).hexdigest() == entry['H']['payload_sha256'], 'H payload hash mismatch')
            answer = descriptors(a, cell_list(True) if query else None)
            del a
            budget.check('loaded:' + entry['image_id'])
            return answer
        for cls in CLASSES:
            class_entries = [x for x in selected if x['class_name'] == cls]
            banks = []
            for entry in class_entries:
                if entry['stage_role'] == 'donor':
                    bank = load(entry)
                    bank.update(image_id=entry['image_id'], group_id=entry['group_id'],
                                permutation=permutations[cls, entry['image_id']])
                    banks.append(bank)
            for entry in class_entries:
                if entry['stage_role'] != 'query':
                    continue
                query = load(entry, query=True)
                expected = {arm: match_queries(query, banks, arm, entry['group_id'], chunk=32) for arm in ARMS}
                for i, cell in enumerate(query['cells']):
                    row = lookup[cls, entry['image_id'], *cell]
                    require(set(row) == {'class_name', 'image_id', 'tile', 'row', 'col', 'query_group_id', 'query_native_xy', 'query_canvas_xy', 'arms'}, 'Unexpected query record schema')
                    require(row['query_group_id'] == entry['group_id'] and set(row['arms']) == set(ARMS), 'Query group/arm mismatch')
                    native, canvas = token_coordinates(*entry['native_wh'], cell)
                    for name, coords in [('query_native_xy', native), ('query_canvas_xy', canvas)]:
                        require(len(row[name]) == 2, 'Wrong coordinate dimensionality')
                        for got, exp in zip(row[name], coords):
                            close(got, exp, name, atol=1e-9)
                    for arm in ARMS:
                        max_error = max(max_error, compare_match(row['arms'][arm], expected[arm][i], arm))
                    queries_checked += 1
                budget.check('audited:' + entry['image_id'])
                print(json.dumps(dict(stage='QUERY_AUDITED', image_id=entry['image_id'], queries_checked=queries_checked)), flush=True)
            del banks
        require(queries_checked == 768, 'Incomplete independent query audit')
        require(verified == receipt['source_sha256'], 'Consumed source identity set differs from producer')
        budget.check('complete')
        result.update(status='PASS_INDEPENDENT_NORMAL_CPU_INTERFACE_AUDIT', query_records_verified=768,
                      arm_records_verified=2304, donor_records_verified=4608, selected_normal_files_verified=24,
                      permutation_images_verified=300, exact_donor_and_pairing_identity=True,
                      max_abs_distance_error=max_error, distance_atol=2e-6, coordinate_atol=1e-9,
                      source_sha256=verified, output_sha256=receipt['output_sha256'],
                      limitations=['Only 24 normal H arrays and 768 fixed query centers; not full50-fit calibration or test evaluation.',
                                   'Real HF witness mapping and veto decisions are not exercised by this normal-feature interface audit.',
                                   'Independent formulas and reductions; shared NumPy float32 GEMM primitive and frozen precision.',
                                   'Unknown source groups remain unknown; two different IDs do not prove independence.'])
    except Exception as exc:
        result.update(error=repr(exc), queries_verified_before_failure=queries_checked, source_sha256=verified)
        raise
    finally:
        signal.alarm(0)
        result.update(elapsed_seconds=time.monotonic()-budget.start,
                      producer_elapsed_seconds=receipt['elapsed_seconds'],
                      combined_elapsed_seconds=receipt['elapsed_seconds']+time.monotonic()-budget.start,
                      runtime_observations=budget.observations, python=sys.version, numpy=np.__version__)
        with output.open('x') as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'query_records_verified', 'max_abs_distance_error', 'elapsed_seconds')}))
    return result


if __name__ == "__main__":
    main()
