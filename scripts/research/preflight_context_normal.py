"""Prepare/seal, then explicitly run the bounded normal-only CPU interface check.

prepare reads metadata only. run authenticates 24 selected normal H payloads,
uses 768 fixed query centers, and never fits q95 or reads anomaly features/maps.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from collections import Counter
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
import context_normal_core as core

PLAN_SHA = '896f44bf8c890a462a4c21440b813b28a20e1d608ba0572b63ce7e4d891e30f5'
BUNDLE_SHA = 'dede3ad78cd440ca2c28541bf039c842e173b3c9dc4b81212256c2946383a329'
GEOMETRY_SHA = '424aaf1250198e1cdac8374798fbc46240cba6ff2a64dc1b7a7722407c1a498f'
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
QUERY_CELLS = np.asarray([(t, r, c) for t in range(4) for r in (2, 11, 20, 29)
                          for c in (2, 11, 20, 29)], np.int32)
ARM_MODES = {'CenterNormal': 'center', 'ContextNormal': 'context', 'ShuffledPair': 'shuffled'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def bound(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)


def verify(descriptor):
    p = Path(descriptor['path'])
    core.require(p.stat().st_size == descriptor['bytes'] and sha(p) == descriptor['sha256'],
                 'source hash/size mismatch: ' + str(p))
    return p


def prepare(args):
    core.require(not args.output.exists(), 'protocol output must be new')
    core.require(sha(args.plan) == PLAN_SHA and sha(args.bundle) == BUNDLE_SHA and
                 sha(args.geometry) == GEOMETRY_SHA, 'frozen metadata source mismatch')
    plan, bundle = read(args.plan), read(args.bundle)
    core.require(tuple(sorted(plan['groups'])) == CLASSES, 'class population changed')
    entries = {x['image_id']: x for x in bundle['images']}
    known = read(args.known_groups) if args.known_groups else {}
    fits = []
    for cls in CLASSES:
        ids = sorted(plan['groups'][cls]['normal_fit'])
        core.require(len(ids) == 50, 'normalfit count changed')
        for image in ids:
            row = entries[image]
            core.require(row['class_name'] == cls and row['role'] == 'normal_fit' and
                         row['condition'] == 'clean', 'non-normal fit identity')
            fits.append(row)
    groups = core.exclusion_group_ids(fits, known)
    selected = []
    for cls in CLASSES:
        for i, image in enumerate(sorted(plan['groups'][cls]['normal_fit'])[:4]):
            entry = entries[image]
            h = dict(entry['H'])
            h['path'] = str((args.bundle.parent / h['path']).resolve())
            core.require(h['shape'] == [4, 32, 32, 384] and h['dtype'] == 'float32' and
                         h['order'] == 'C', 'H descriptor shape mismatch')
            selected.append(dict(class_name=cls, image_id=image, source_role='normal_fit',
                condition='clean', stage_role='query' if i < 2 else 'donor',
                group_id=groups[image], native_wh=entry['native_wh'],
                source_image_file_sha256=entry['source_image_file_sha256'], H=h))
    metadata = {n: bound(p) for n, p in dict(plan=args.plan, bundle=args.bundle,
        token_geometry=args.bundle.parent / 'token_geometry.json',
        recipe_H=args.bundle.parent / 'recipe_H.json', export_receipt=args.bundle.parent / 'receipt.json',
        geometry_source=args.geometry, design=args.design).items()}
    core.require(metadata['token_geometry']['sha256'] == bundle['lineage']['token_geometry_manifest_sha256']
                 and metadata['recipe_H']['sha256'] == bundle['lineage']['preprocessing_recipe_sha256_by_branch']['H'],
                 'geometry/recipe differs from sealed bundle lineage')
    export = read(args.bundle.parent/'receipt.json')
    core.require(export['bundle_sha256'] == BUNDLE_SHA and export['lineage'] == bundle['lineage'],
                 'export receipt does not authenticate bundle lineage')
    if args.known_groups:
        metadata['known_groups'] = bound(args.known_groups)
    protocol = dict(version='context-normal-cpu-interface-v1', status='PREPARED_NOT_RUN',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), metadata=metadata,
        source_code={'core': bound(Path(core.__file__)), 'preflight': bound(__file__)},
        selected_images=selected, normal_fit_group_ids=groups,
        shuffle_population=[dict(class_name=x['class_name'], image_id=x['image_id'], length=3136)
                            for x in sorted(fits, key=lambda x: (x['class_name'], x['image_id']))],
        query_cells=QUERY_CELLS.tolist(), query_count=768, arms=ARM_MODES,
        sector_offsets=[[list(p) for p in s] for s in core.SECTORS],
        numeric=dict(input='float32 normalized H, per-token norm tolerance2e-5',
            mean='float32 mean of4 vectors', norm='numpy.linalg.norm after mean.astype(float64)',
            descriptor='divide float64 mean by float64 norm,cast sector tofloat32; concatenate and divide float32(2)',
            retrieval='float32 GEMM; max(float32(0),float32(1)-dot)',
            center='float32 numpy.dot; same clamped cosine distance',
            ties='exact computed distance then image_id,tile,row,col; do not use tolerance for ordering',
            query_chunk=32,
            comparison_atol=2e-6, coordinate_atol=1e-9),
        coordinates=dict(view='(14*col+6.5,14*row+6.5)',
            native='inverse rotation then native half-open crop half-pixel resize',
            canvas='rounded stitch canvas box half-pixel resize; not native-coordinate scaling'),
        shuffle=dict(generator='PCG64', seed=20261025, order='class_name,image_id sorted; whole300fit population',
                     canonical_cells='tile then row2..29 then col2..29; permutation changes center only'),
        resources=dict(threads=1, max_rss_bytes=2 * 1024**3, max_wall_seconds=1200,
            independent_audit_max_seconds=600, combined_max_wall_seconds=1800,
            address_space_hard_limit_bytes=2 * 1024**3),
        prohibited=dict(fit_q95=True, anomaly_features=True, GT=True, encoder=True, GPU=True,
                        old_cache_mutation=True, automatic_failure_retry=True),
        scope='24normalH files;12queries x64centers,12donors. Interface check only, not50library qualification.',
        prepared_array_checks='declared source hashes only; full payload SHA/norm verification belongs to authorized run')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, protocol)
    print(json.dumps(dict(status=protocol['status'], protocol=str(args.output),
                          protocol_sha256=sha(args.output), selected_normal_files=len(selected))))


def json_gz(path, value):
    with Path(path).open('xb') as f:
        with gzip.GzipFile(fileobj=f, mode='wb', filename='', mtime=0) as z:
            z.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


class Guard:
    def __init__(self, limits):
        self.start = time.monotonic()
        self.limits = limits
        self.observations = []
        core.require(sys.platform.startswith('linux'), 'real interface run requires Linux resource guards')
        cap = int(limits['address_space_hard_limit_bytes'])
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU_WALL_CAP')))
        signal.alarm(int(limits['max_wall_seconds']))
        self.check('startup')

    def check(self, stage):
        count = len(list(Path('/proc/self/task').iterdir()))
        rss = peak_rss()
        elapsed = time.monotonic() - self.start
        self.observations.append(dict(stage=stage, actual_linux_threads=count,
                                      peak_rss_bytes=rss, elapsed_seconds=elapsed))
        core.require(count == 1, 'single-thread protocol violation: tasks=' + str(count))
        core.require(rss <= self.limits['max_rss_bytes'], 'RSS cap exceeded: bytes=' + str(rss))
        core.require(elapsed < self.limits['max_wall_seconds'], 'CPU wall cap exceeded')


def coordinates(cells, geometry):
    native, canvas = [], []
    core.require(len(geometry['rotations']) == 1 and geometry['rotations'][0]['angle_degrees'] == 0,
                 'normalquery geometry must be angle0')
    inverse = np.asarray(geometry['rotations'][0]['inverse_2x3'], np.float64)
    for tile, row, col in cells:
        u, v = inverse @ np.asarray([14 * int(col) + 6.5, 14 * int(row) + 6.5, 1.])
        xy = []
        for name in ('boxes_native_half_open', 'boxes_canvas_half_open'):
            x0, y0, x1, y1 = geometry[name][int(tile)]
            xy.append([float(x0 + (u + .5) * (x1 - x0) / 448 - .5),
                       float(y0 + (v + .5) * (y1 - y0) / 448 - .5)])
        native.append(xy[0]); canvas.append(xy[1])
    return native, canvas


def validate_selection(p):
    """Re-derive the allowed normal identities and paths before opening any array."""
    core.require(p['metadata']['plan']['sha256'] == PLAN_SHA and
                 p['metadata']['bundle']['sha256'] == BUNDLE_SHA and
                 p['metadata']['geometry_source']['sha256'] == GEOMETRY_SHA,
                 'frozen source identity changed')
    plan, bundle = read(p['metadata']['plan']['path']), read(p['metadata']['bundle']['path'])
    entries = {x['image_id']: x for x in bundle['images']}
    root = Path(p['metadata']['bundle']['path']).parent
    expected, fits = [], []
    for cls in CLASSES:
        ids = sorted(plan['groups'][cls]['normal_fit'])
        core.require(len(ids) == 50, 'fit population changed')
        fits.extend(entries[i] for i in ids)
        expected.extend((cls, image, 'query' if j < 2 else 'donor') for j, image in enumerate(ids[:4]))
    known = read(p['metadata']['known_groups']['path']) if 'known_groups' in p['metadata'] else {}
    groups = core.exclusion_group_ids(fits, known)
    core.require(groups == p['normal_fit_group_ids'], 'exclusion groups changed')
    for record, (cls, image, role) in zip(p['selected_images'], expected):
        entry = entries[image]
        h = dict(entry['H']); h['path'] = str((root/h['path']).resolve())
        core.require(entry['role'] == 'normal_fit' and entry['class_name'] == cls and entry['condition'] == 'clean',
                     'source entry is not eligible normalfit')
        core.require(record == dict(class_name=cls,image_id=image,source_role='normal_fit',condition='clean',
                     stage_role=role,group_id=groups[image],native_wh=entry['native_wh'],
                     source_image_file_sha256=entry['source_image_file_sha256'],H=h),
                     'selected image/path does not match frozen normal source')
    expected_shuffle = [dict(class_name=x['class_name'],image_id=x['image_id'],length=3136)
                        for x in sorted(fits,key=lambda x:(x['class_name'],x['image_id']))]
    core.require(expected_shuffle == p['shuffle_population'], 'shuffle population changed')
    core.require(p['metadata']['token_geometry']['sha256'] == bundle['lineage']['token_geometry_manifest_sha256']
                 and p['metadata']['recipe_H']['sha256'] == bundle['lineage']['preprocessing_recipe_sha256_by_branch']['H'],
                 'bundle geometry/recipe lineage mismatch')


def run(args):
    core.require(args.execute_cpu, 'explicit --execute-cpu required')
    core.require(sha(args.protocol) == args.protocol_sha256, 'sealed protocol SHA mismatch')
    p = read(args.protocol)
    core.require(p['version'] == 'context-normal-cpu-interface-v1', 'wrong protocol')
    core.require(p['source_code']['core']['sha256'] == sha(core.__file__) and
                 p['source_code']['preflight']['sha256'] == sha(__file__), 'executed source not frozen')
    core.require(p['query_cells'] == QUERY_CELLS.tolist() and p['query_count'] == 768 and
                 p['arms'] == ARM_MODES and len(p['selected_images']) == 24, 'CPU scope changed')
    core.require(p['sector_offsets'] == [[list(x) for x in s] for s in core.SECTORS] and
                 p['numeric']['query_chunk'] == 32 and p['shuffle']['seed'] == 20261025 and
                 p['shuffle']['generator'] == 'PCG64', 'frozen arithmetic/shuffle changed')
    core.require(p['resources']['max_wall_seconds'] <= 1200 and p['resources']['max_rss_bytes'] <= 2*1024**3
                 and p['resources']['threads'] == 1, 'resource scope changed')
    core.require(not args.output.exists(), 'output must be new')
    bundle_root = Path(p['metadata']['bundle']['path']).parent
    core.require(not args.output.resolve().is_relative_to(bundle_root.resolve()), 'output inside frozen cache')
    args.output.mkdir(parents=True)
    verified, rows, guard = {}, [], None
    try:
        guard = Guard(p['resources'])
        for name, desc in {**p['metadata'], **p['source_code']}.items():
            verify(desc); verified[desc['path']] = desc['sha256']
        validate_selection(p)
        geometry = {x['image_id']: x for x in read(p['metadata']['token_geometry']['path'])['images']}
        for entry in p['selected_images']:
            g = geometry[entry['image_id']]; w,h = entry['native_wh']
            cw,ch = round(4*w/7),round(4*h/7)
            boxes = [[x,y,x+cw,y+ch] for y in (0,h-ch) for x in (0,w-cw)]
            canvas = [[round(v*448/(w if k%2==0 else h)) for k,v in enumerate(b)] for b in boxes]
            core.require(g['native_wh'] == [w,h] and g['boxes_native_half_open'] == boxes and
                         g['boxes_canvas_half_open'] == canvas, 'frozen geometry formula mismatch')
        # Full shuffle stream includes all300 identities, even excluded/unloaded images.
        permutations = core.build_permutations([(x['class_name'], x['image_id'], x['length'])
                                               for x in p['shuffle_population']])
        shuffled = dict(generator='PCG64', seed=20261025,
            canonical_cells=core.complete_cells().tolist(), payload_dtype='<i8',
            images=[dict(class_name=k[0], image_id=k[1], permutation=v.tolist(),
                         payload_sha256=core.permutation_sha256(v)) for k, v in permutations.items()])
        json_gz(args.output / 'permutations.json.gz', shuffled)
        def load(entry, cells=None):
            desc = entry['H']; path = verify(desc)
            a = np.load(path, mmap_mode='r', allow_pickle=False)
            core.require(a.shape == (4,32,32,384) and a.dtype == np.float32 and a.flags.c_contiguous,
                         'invalid normal H array')
            core.require(np.isfinite(a).all(), 'nonfinite normal H input')
            core.require(core._unit_valid(a.reshape(-1,384)).all(), 'nonunit normal H input')
            core.require(hashlib.sha256(a.tobytes()).hexdigest() == desc['payload_sha256'], 'H payload SHA mismatch')
            verified[str(path)] = desc['sha256']
            result = core.describe_tokens(a, cells)
            core.require(result.valid.all(), 'normal interface has invalid requested descriptor')
            del a
            guard.check('loaded:' + entry['image_id'])
            return result
        for cls in CLASSES:
            entries = [x for x in p['selected_images'] if x['class_name'] == cls]
            query_entries = [x for x in entries if x['stage_role'] == 'query']
            donor_entries = [x for x in entries if x['stage_role'] == 'donor']
            core.require(len(query_entries) == len(donor_entries) == 2 and
                         all(x['source_role'] == 'normal_fit' and x['condition'] == 'clean' for x in entries),
                         'non-normal/missing stage identity')
            donors = [core.DonorImage(x['image_id'], x['group_id'], load(x),
                       permutations[(cls,x['image_id'])]) for x in donor_entries]
            for entry in query_entries:
                query = load(entry, QUERY_CELLS)
                native_xy, canvas_xy = coordinates(QUERY_CELLS, geometry[entry['image_id']])
                results = {}
                for arm, mode in ARM_MODES.items():
                    m = core.search_two(query, donors, mode=mode, exclude_group=entry['group_id'], q_chunk=32)
                    core.require(m.valid.all(), 'normal interface insufficient/invalid donor groups')
                    results[arm] = m
                    guard.check(cls + ':' + entry['image_id'] + ':' + arm)
                for i, (tile,row,col) in enumerate(QUERY_CELLS):
                    arms = {name:dict(valid=bool(m.valid[i]), reason=m.reasons[i],
                        ctx_used=name != 'CenterNormal', C=float(m.C[i]), R=float(m.R[i]), donors=m.donors[i])
                        for name,m in results.items()}
                    rows.append(dict(class_name=cls, image_id=entry['image_id'], tile=int(tile),
                        row=int(row), col=int(col), query_group_id=entry['group_id'],
                        query_native_xy=native_xy[i], query_canvas_xy=canvas_xy[i], arms=arms))
                print(json.dumps(dict(stage='QUERY_COMPLETE', class_name=cls,image_id=entry['image_id'],
                    query_centers=len(rows), elapsed_seconds=time.monotonic()-guard.start)),flush=True)
            del donors
        core.require(len(rows) == 768, 'query population incomplete')
        core.require(sum(str(x).endswith('_H.npy') for x in verified) == 24, 'H payload coverage incomplete')
        json_gz(args.output / 'query_records.json.gz', rows)
        guard.check('complete')
        result = dict(status='PASS_NORMAL_CPU_INTERFACE_ONLY', protocol_sha256=args.protocol_sha256,
            source_sha256=verified, query_records=768, arm_records=2304, selected_normal_files=24,
            output_sha256={n:sha(args.output/n) for n in ('query_records.json.gz','permutations.json.gz')},
            source_code_sha256={k:v['sha256'] for k,v in p['source_code'].items()},
            elapsed_seconds=time.monotonic()-guard.start, peak_rss_bytes=peak_rss(),
            thread_observations=guard.observations, python=sys.version,numpy=np.__version__,
            q95_fitted=False, candidate_predictions=False, anomaly_features_read=0, new_encoder_forwards=0,
            new_gpu_jobs=0, real_hf_maps_read=0,
            real_checks=['normal_H_payloads', '768fixednormalcenter_matches', 'normal_token_coordinates'],
            synthetic_only_checks=['HF_witness_mapping', 'binary_veto_gate'],
            qualification_scope='Normal H/coordinate interface only; no real HF alerts, full50library or test qualification')
        write(args.output/'receipt.json',result)
        signal.alarm(0)
        print(json.dumps({k:result[k] for k in ('status','query_records','arm_records','elapsed_seconds','peak_rss_bytes')}),flush=True)
    except Exception as exc:
        write(args.output/'failure.json',dict(status='FAILED_NO_AUTO_RETRY',error=repr(exc),
            protocol_sha256=args.protocol_sha256, verified_source_sha256=verified, completed_query_centers=len(rows),
            thread_observations=[] if guard is None else guard.observations, peak_rss_bytes=peak_rss()))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    a=sub.add_parser('prepare')
    for name in ('bundle','plan','geometry','design','output'):
        a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--known-groups',type=Path)
    b=sub.add_parser('run');b.add_argument('--protocol',type=Path,required=True)
    b.add_argument('--protocol-sha256',required=True);b.add_argument('--output',type=Path,required=True)
    b.add_argument('--execute-cpu',action='store_true')
    args=parser.parse_args();(prepare if args.stage=='prepare' else run)(args)


if __name__=='__main__':
    main()
