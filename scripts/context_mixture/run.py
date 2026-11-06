"""Stage-A-only runner. Qualify on normal data, freeze scales/cal, then seal scores."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

os.environ.setdefault('XFORMERS_DISABLED', '1')
import cv2
import faiss
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from scripts.context_mixture import core
from scripts.crop_fusion.core import bank, distances, keep_mask, top1 as baseline_top1

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT/'research/outputs/reference_difference_design_v1'
RESULT = ROOT/'research/outputs/context_mixture_pilot_v1'
BASE = Path('/data/disk1/home/kgliang033/projects')
ORIGINAL = BASE/'aiaa3201'
OLD = Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03')
DATA = {'visa_old': ORIGINAL/'data/visa_course/raw',
        'visa_new': BASE/'aiaa3201-member-b-baselines/data/visa12/raw',
        'mvtec_ad': BASE/'aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw'}
BASE_ARMS = ('AD_official', 'W_map_top1', 'CropFusion_K', 'LoFusion_K')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def arrsha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def feature_key(ds, image, angle=0):
    return hashlib.sha256(f'{ds}|{image}|{angle}|whole'.encode()).hexdigest()[:24]


def data_path(ds, image):
    if ds == 'mvtec_ad':
        return DATA[ds]/image
    a = DATA['visa_old']/image
    return a if a.exists() else DATA['visa_new']/image


def assert_stage_a(contract):
    """Authorization enforced independently of CLI, not merely documented."""
    assert contract['stage'] == 'development_replay' and contract['execution_permitted'] is True
    manifest = read(DESIGN/'selection_manifest.json')
    a = manifest['stages'][0]
    assert a['id'] == contract['stage']
    assert contract['scope'] == a['cohorts']
    assert len(contract['scope']) == 4
    assert sum(len(x['test']) for x in contract['scope']) == 379
    assert sum(x['test_normal_count'] for x in contract['scope']) == 251
    assert contract['arms'] == read(DESIGN/'architecture_protocol.json')['arms']
    assert contract['budget']['full_dino_views'] == 15187
    assert contract['budget']['wall_seconds'] == 7200


class Run:
    def __init__(self, output):
        self.out = Path(output)
        self.out.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.start_unix = time.time()
        self.views = self.stem_views = 0
        self.phase = 'preflight'
        self.c = read(RESULT/'contract.json')
        self.spec = read(DESIGN/'architecture_protocol.json')
        assert_stage_a(self.c)
        for p, h in self.c['frozen_inputs'].items():
            assert sha(ROOT/p) == h, p
        for p, h in self.c['implementation_sources'].items():
            assert sha(ROOT/p) == h, p
        assert read(RESULT/'cpu_qualification.json')['status'] == 'PASS'
        self.allowed = {(s['dataset'], p): s for s in self.c['scope']
                        for p in s['reference']+s['calibration']+s['test']}
        self.assets = {}
        self.scale_records = {}
        self.map_index = []
        self.rows = []
        self.thresholds = {}
        self.last_disk = 0
        self.trace = []
        torch.set_num_threads(6)
        faiss.omp_set_num_threads(6)
        cv2.setNumThreads(1)
        torch.manual_seed(0)
        np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        save(self.out/'contract.json', self.c)
        self.verify_sources()
        self.verify_baseline_cache()
        self.load_model()

    def check(self):
        b = self.c['budget']
        if time.monotonic()-self.start > b['wall_seconds']:
            raise RuntimeError('Stage A wall-clock cap exceeded')
        if self.views > b['full_dino_views'] or self.stem_views > b['stem_projection_views']:
            raise RuntimeError('Stage A forward cap exceeded')
        if torch.cuda.is_initialized() and max(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) > b['gpu_gib']*2**30:
            raise RuntimeError('GPU memory cap exceeded')
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == 'darwin' else rss*1024
        if rss_bytes > b['ram_gib']*2**30:
            raise RuntimeError('RAM cap exceeded')
        if time.monotonic()-self.last_disk > 30:
            size = sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())
            if size > b['new_disk_gib']*2**30:
                raise RuntimeError('New disk cap exceeded')
            self.last_disk = time.monotonic()

    def verify_sources(self):
        snap = read(ROOT/'research/course/source_snapshots.json')
        trees = {}
        for repo, commit in [('AnomalyDINO', self.spec['provenance']['official_source_commit']),
                             ('dinov2', self.spec['provenance']['dinov2_source_commit'])]:
            s = snap[repo]
            assert s['commit'] == commit
            src = ORIGINAL/'third_party'/repo
            hashes = {p: sha(src/p) for p in s['files']}
            assert hashes == s['files']
            assert {str(p.relative_to(src)) for p in src.rglob('*.py')}.issubset(hashes)
            trees[repo] = dict(commit=commit, files=hashes)
        weight = sha(ORIGINAL/'weights/dinov2_vits14_pretrain.pth')
        assert weight == self.spec['provenance']['weight_expected_sha256']
        env = {n: importlib.metadata.version(n) for n in
               ['torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'scikit-learn', 'faiss-cpu']}
        self.source = dict(stage=self.c['stage'], contract_sha256=sha(RESULT/'contract.json'),
                           implementation_sources=self.c['implementation_sources'], source_trees=trees,
                           weight=weight, environment=env, cv2=cv2.__version__,
                           resource_snapshot=subprocess.check_output(['nvidia-smi'], text=True),
                           gpu=torch.cuda.get_device_name(0), start_unix=self.start_unix)
        save(self.out/'source_receipt.json', self.source)

    def verify_baseline_cache(self):
        seal = read(OLD/'score_seal.json')
        assert seal['status'] == 'SEALED_BEFORE_GT_EVALUATION'
        for p, h in self.c['baseline_receipts'].items():
            assert sha(OLD/p) == h, ('old receipt', p)
        for p, h in seal['files'].items():
            assert sha(OLD/p) == h
        old_source = read(OLD/'source_receipt.json')
        assert old_source['weight'] == self.source['weight']
        assert old_source['environment'] == {**self.source['environment'], 'opencv-python': 'NOT_INSTALLED_AS_THIS_DISTRIBUTION'}
        assert old_source['cv2'] == self.source['cv2']
        for p, h in old_source['files'].items():
            # Actual frozen producer, not a later checkout with similar filenames.
            frozen = Path(self.c['baseline_source_root'])/p
            assert sha(frozen) == h, p
        parent = read(OLD/'contract.json')
        assert [(s['dataset'], s['class_name'], s['reference'], s['calibration'], s['test']) for s in parent['scope']] == [
            (s['dataset'], s['class_name'], s['reference'], s['calibration'], s['test']) for s in self.c['scope']]
        self.old_rows = {(x['dataset'], x['image']): x for x in read(OLD/'scores.json')}
        self.old_maps = {(x['dataset'], x['image']): x for x in read(OLD/'maps.json')}
        old_assets = read(OLD/'assets.json')
        for (ds, name), s in self.allowed.items():
            assert old_assets[f'{ds}:{name}'] == s['expected_assets'][name]['image_sha256']
        assert old_source['files']['scripts/crop_fusion/core.py'] == sha(ROOT/'scripts/crop_fusion/core.py')
        for repo, tree in self.source['source_trees'].items():
            assert old_source['source_trees'][repo]['files'] == tree['files']
        assert len(self.old_rows) == 459 and len(self.old_maps) == 379
        for s in self.c['scope']:
            sizes = {tuple(v['size_wh']) for v in s['expected_assets'].values()}
            assert len(sizes) == 1
        save(self.out/'baseline_cache_qualification.json', dict(status='PROVENANCE_PASS_FRESH_NORMAL_CHECK_PENDING',
             old_output=str(OLD), receipts=self.c['baseline_receipts'], scope='stage A only',
             caveat='Fresh whole/official normal qualification and per-query input/feature checks required.'))

    def load_model(self):
        sys.path[:0] = [str(ORIGINAL/'third_party/dinov2'), str(ORIGINAL/'third_party/AnomalyDINO')]
        from dinov2.hub.backbones import dinov2_vits14
        from src.backbones import DINOv2Wrapper
        from src.utils import rotate_image
        def local_load(repo, name, *a, **kw):
            assert repo == 'facebookresearch/dinov2' and name == 'dinov2_vits14'
            model = dinov2_vits14(pretrained=False)
            model.load_state_dict(torch.load(ORIGINAL/'weights/dinov2_vits14_pretrain.pth',
                                             map_location='cpu', weights_only=True), strict=True)
            return model.eval().requires_grad_(False)
        with patch('torch.hub.load', local_load):
            self.model = DINOv2Wrapper('dinov2_vits14', 'cuda:0', 448, False)
        self.resize = self.model.transform.transforms[0]
        self.rotate = rotate_image
        original = self.model.extract_features
        def official_extract(t):
            self.check()
            if self.views >= self.c['budget']['full_dino_views']:
                raise RuntimeError('Forward cap before official call')
            self.views += 1
            f = original(t)
            self.trace.append((arrsha(t.numpy()), f.copy()))
            return f
        self.model.extract_features = official_extract
        mask = self.model.compute_background_mask
        def stable_mask(*args, **kwargs):
            np.random.seed(0)
            return mask(*args, **kwargs)
        self.model.compute_background_mask = stable_mask

    def rgb(self, ds, path):
        s = self.allowed[ds, path]  # Any stage B or unknown identifier is rejected here.
        a = s['expected_assets'][path]
        p = data_path(ds, path)
        got = sha(p)
        assert got == a['image_sha256'], (ds, path)
        self.assets[f'{ds}:{path}'] = got
        image = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert list(image.shape[1::-1]) == a['size_wh']
        return image

    @torch.inference_mode()
    def encode(self, tensor):
        self.check()
        if self.views >= self.c['budget']['full_dino_views']:
            raise RuntimeError('Forward cap before model call')
        self.views += 1
        out = self.model.model.forward_features(tensor[None].to('cuda:0'))
        return out['x_norm_patchtokens'][0].cpu().numpy(), out['x_norm_clstoken'][0].cpu().numpy()

    def whole(self, ds, path, angle=0):
        rgb = self.rgb(ds, path)
        if angle:
            rgb = self.rotate(rgb, angle)
        t, grid = self.model.prepare_image(rgb)
        f, cls = self.encode(t)
        p = OLD/'features'/f'{feature_key(ds, path, angle)}.npz'
        assert p.exists(), ('required frozen whole cache absent', ds, path, angle)
        with np.load(p, allow_pickle=False) as old:
            assert str(old['input_sha256']) == arrsha(t.numpy())
            assert tuple(old['grid']) == tuple(grid)
            error = float(np.abs(f-old['features']).max())
            assert error <= 2e-5, ('cached features', error)
        return rgb, f, cls, tuple(grid), error

    def official_qualification(self):
        self.phase = 'official_qualification'
        from src.detection import run_anomaly_detection
        from src.utils import dists2map
        import tifffile
        rows = []
        for s in self.c['scope']:
            ds, cl = s['dataset'], s['class_name']
            root = self.out/'qualification'/ds/cl
            train = root/'dataset'/cl/'train/good'
            test = root/'dataset'/cl/'test/good'
            train.mkdir(parents=True)
            test.mkdir(parents=True)
            for name in s['reference']:
                self.rgb(ds, name)
                (train/Path(name).name).symlink_to(data_path(ds, name))
            for name in s['calibration'][:2]:
                self.rgb(ds, name)
                (test/Path(name).name).symlink_to(data_path(ds, name))
            self.trace = []
            scores, _, _ = run_anomaly_detection(self.model, cl, str(root/'dataset'), 4, {cl: []}, str(root/'official'),
                       masking=s['official_query_masking'], mask_ref_images=False, rotation=True,
                       faiss_on_cpu=True, seed=0, save_patch_dists=True, save_tiffs=True)
            trace = self.trace
            self.trace = []
            refs = []
            i = 0
            for name in s['reference']:
                for angle in range(0, 360, 45):
                    rgb, f, cls, grid, cache_error = self.whole(ds, name, angle)
                    t, _ = self.model.prepare_image(rgb)
                    assert arrsha(t.numpy()) == trace[i][0]
                    assert np.abs(f-trace[i][1]).max() <= 2e-5
                    refs.append(f)
                    i += 1
            index = bank(refs)
            for name in s['calibration'][:2]:
                rgb, f, cls, grid, cache_error = self.whole(ds, name)
                t, _ = self.model.prepare_image(rgb)
                assert arrsha(t.numpy()) == trace[i][0]
                assert np.abs(f-trace[i][1]).max() <= 2e-5
                i += 1
                keep = keep_mask(f, grid, s['official_query_masking'])
                np.random.seed(0)
                official_keep = self.model.compute_background_mask(f, grid, masking_type=s['official_query_masking'])
                if not s['official_query_masking']:
                    official_keep = np.ones(grid, bool)
                assert np.array_equal(keep, np.asarray(official_keep).reshape(grid))
                dist = distances(index, f, grid, keep)
                filename = root/'official/anomaly_maps/seed=0'/cl/'test/good'/Path(name).stem
                d0 = np.load(str(filename)+'.npy')
                m0 = tifffile.imread(str(filename)+'.tiff')
                m = dists2map(dist, rgb.shape)
                errors = dict(distance=float(np.abs(dist-d0).max()), map=float(np.abs(m-m0).max()),
                              score=abs(baseline_top1(dist)-scores['good/'+Path(name).name]), cached_feature=cache_error,
                              cached_score=abs(baseline_top1(dist)-self.old_rows[ds, name]['scores']['AD_official']))
                assert max(errors.values()) <= 2e-5, (ds, cl, errors)
                rows.append(dict(dataset=ds, class_name=cl, image=name, errors=errors, keep_equal=True))
            assert i == len(trace) == 34
            self.check()
            print('OFFICIAL_PASS', ds, cl, self.views, flush=True)
        assert len(rows) == 8 and self.views == 272
        save(self.out/'official_qualification.json', dict(status='PASS', stage=self.c['stage'],
             scope='four stage-A classes,K4,first2normalcal,unmodified official runner', rows=rows,
             full_dino_views=self.views, tolerance=2e-5))
        save(self.out/'baseline_cache_qualification.json', dict(status='PASS', old_output=str(OLD),
             receipts=self.c['baseline_receipts'], whole_fresh_normal_pairs=8,
             qualification_sha256=sha(self.out/'official_qualification.json')))

    def feature_set(self, rgb):
        g = core.geometry(rgb, self.resize)
        context, masks = [], []
        for box in core.regions(g.field_hw):
            t, metadata = core.masked_input(rgb, self.resize, g, box)
            _, c = self.encode(t)
            context.append(c)
            masks.append(metadata)
        proj = self.model.model.patch_embed.proj
        if self.stem_views+2 > self.c['budget']['stem_projection_views']:
            raise RuntimeError('Stem cap before projection')
        self.stem_views += 2  # Attempted upper bound also charges an interrupted pair.
        d = core.detail(rgb, g, proj.weight, proj.bias, resize=self.resize, device='cuda:0')
        ld = core.detail(rgb, g, proj.weight, proj.bias, low=True, resize=self.resize, device='cuda:0')
        self.check()
        return g, np.array(context), d, ld, masks

    def native_qualification(self):
        self.phase = 'native_qualification'
        rows = []
        for s in self.c['scope']:
            rgb = self.rgb(s['dataset'], s['calibration'][0])
            g = core.geometry(rgb, self.resize)
            for box in [next(core.regions(g.field_hw))]:
                a, meta = core.masked_input(rgb, self.resize, g, box)
                changed = rgb.copy()
                y0, x0, y1, x1 = meta['original_premask']
                changed[y0:y1, x0:x1] = 255-changed[y0:y1, x0:x1]
                b, _ = core.masked_input(changed, self.resize, g, box)
                assert torch.equal(a, b)
                _, ca = self.encode(a)
                _, cb = self.encode(b)
                err = float(np.abs(core.normalize_cls(ca)-core.normalize_cls(cb)).max())
                delta = float(np.linalg.norm(core.normalize_cls(ca)-core.normalize_cls(cb)))
                # For unit references, ||delta logits||inf <= ||delta CLS||2/tau;
                # the softmax row absolute derivative sum is <=1/2.
                prior_max_bound = delta/(2*.05)
                assert err <= 1e-7 and prior_max_bound <= 1e-7
                rows.append(dict(dataset=s['dataset'], class_name=s['class_name'], context_tensor_equal=True,
                                 context_max=err, prior_max_bound=prior_max_bound,
                                 context_cls_bitwise_equal=bool(np.array_equal(ca, cb)),
                                 geometry=dict(original=g.original_hw, whole=g.whole_hw,
                                                              fine=g.fine_hw, field=g.field_hw), **meta))
            proj = self.model.model.patch_embed.proj
            stem_checks = []
            for low in [False, True]:
                self.check()
                if self.stem_views+4 > self.c['budget']['stem_projection_views']:
                    raise RuntimeError('Stem qualification cap before call')
                self.stem_views += 4  # CPU1 + GPU1 + batch2; attempted upper bound.
                cpu = core.detail(rgb, g, proj.weight.detach().cpu(), proj.bias.detach().cpu(),
                                  low=low, resize=self.resize, device='cpu')
                gpu = core.detail(rgb, g, proj.weight, proj.bias, low=low, resize=self.resize, device='cuda:0')
                image = core.fine_rgb(rgb, g, low=low, resize=self.resize)
                x = torch.from_numpy(image.transpose(2, 0, 1).copy()).to('cuda:0')
                x = (x-torch.tensor(core.MEAN, device=x.device)[:, None, None])/torch.tensor(core.STD, device=x.device)[:, None, None]
                with torch.inference_mode():
                    duplicate = F.conv2d(F.pad(x[None].expand(2, -1, -1, -1).contiguous(),
                                              (5, 5, 5, 5), mode='reflect'), proj.weight, proj.bias, stride=4)
                errors = dict(raw=float((cpu[0]-gpu[0].cpu()).abs().max()),
                              stem_cpu_gpu=float((cpu[1]-gpu[1].cpu()).abs().max()),
                              stem_batch_serial=float((duplicate[0].permute(1, 2, 0)-gpu[1]).abs().max()))
                assert max(errors.values()) <= 2e-5, (s['class_name'], low, errors)
                stem_checks.append(dict(low_detail=low, errors=errors, input_sha256=arrsha(image)))
                del cpu, gpu, duplicate
            rows[-1]['stem_checks'] = stem_checks
            self.check()
        save(self.out/'native_qualification.json', dict(status='PASS', rows=rows, full_dino_views=self.views))

    def pilot(self):
        assert read(self.out/'official_qualification.json')['status'] == 'PASS'
        assert read(self.out/'native_qualification.json')['status'] == 'PASS'
        assert read(self.out/'baseline_cache_qualification.json')['status'] == 'PASS'
        self.phase = 'normal_fit'
        for s in self.c['scope']:
            ds, cl = s['dataset'], s['class_name']
            ck = ds+'/'+cl
            self.phase = 'normal_fit'
            refs = sorted(s['reference'])
            hi_groups, lo_groups, contexts, classes, source_ids = [[], []], [[], []], [], [], []
            queries, lo_queries, keeps, query_contexts, masks_meta = [], [], [], [], []
            for source in refs:
                for angle in range(0, 360, 45):
                    rgb, f, cls, grid, err = self.whole(ds, source, angle)
                    rg, c, detail, lo, masks = self.feature_set(rgb)
                    if not contexts:
                        g = rg
                    assert rg == g, (ds, cl, source, angle, 'geometry')
                    for gi in range(2):
                        hi_groups[gi].append(detail[gi])
                        lo_groups[gi].append(lo[gi])
                    contexts.append(c)
                    classes.append(cls)
                    source_ids.append(source)
                    if angle == 0:
                        queries.append(detail)
                        lo_queries.append(lo)
                        keeps.append(keep_mask(f, grid, s['official_query_masking']))
                        query_contexts.append(c)
                    masks_meta.append(dict(source=source, angle=angle, masks=masks))
            hi = tuple(torch.stack(x) for x in hi_groups)
            lo = tuple(torch.stack(x) for x in lo_groups)
            del hi_groups, lo_groups
            contexts = np.array(contexts)
            classes = np.array(classes)
            v, fit = core.fit_variances(queries, hi, query_contexts, contexts, keeps, source_ids, g)
            lv, lfit = core.fit_variances(lo_queries, lo, query_contexts, contexts, keeps, source_ids, g)
            del queries, lo_queries, keeps, query_contexts
            scale_record = dict(variance_raw=v[0], variance_stem=v[1], lo_variances=lv,
                 fit=fit, lo_fit=lfit, source_ids=source_ids, angles=list(range(0, 360, 45))*4,
                 masks=masks_meta, geometry=dict(original=g.original_hw, whole=g.whole_hw, field=g.field_hw))
            scale_path = self.out/'scales'/f'{ds}_{cl}.json'
            save(scale_path, scale_record)
            scale_hash = sha(scale_path)
            self.scale_records[ck] = dict(path=str(scale_path.relative_to(self.out)), sha256=scale_hash,
                                         variance_raw=v[0], variance_stem=v[1], lo_variances=lv)
            save(self.out/'scales.json', self.scale_records)
            print('SCALES_FROZEN', ck, v, lv, 'views', self.views, flush=True)
            self.phase = 'calibration'
            for qi, name in enumerate(s['calibration']+s['test']):
                if qi == 20:
                    assert ck in self.thresholds
                    self.phase = 'test'
                if qi >= 20:
                    assert sha(scale_path) == scale_hash
                    assert sha(threshold_path) == threshold_hash
                self.check()
                query_start = time.monotonic()
                rgb, f, cls, grid, err = self.whole(ds, name)
                qg, c, detail, ld, masks = self.feature_set(rgb)
                assert qg == g, (ck, name, 'geometry')
                keep = keep_mask(f, grid, s['official_query_masking'])
                lp, context_dist = core.log_prior(c, contexts)
                lpo, _ = core.log_prior(np.tile(cls, (16, 1)), np.tile(classes[:, None], (1, 16, 1)))
                maps, posterior = core.compare(detail, hi, v, lp, lpo, g, ld, lo, lv)
                scores = {a: core.top1(core.postprocess(maps[a], keep, g.original_hw)) for a in core.NEW_ARMS}
                old = self.old_rows[ds, name]
                scores.update({a: old['scores'][a] for a in BASE_ARMS})
                role = 'calibration' if qi < 20 else 'test'
                assert role == old['role']
                record = dict(dataset=ds, class_name=cl, image=name, role=role, scores=scores,
                              full_dino_views_cumulative=self.views, cached_feature_max_error=err,
                              shared_inference_seconds=time.monotonic()-query_start,
                              timing_includes='decode/prepare/17DINO/stem/head/map-score; excludes artifact writes; baselines reused')
                self.rows.append(record)
                tag = feature_key(ds, name)
                dest = self.out/'native_fields'/f'{tag}.npz'
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(dest, **maps, keep_grid=keep, original_hw=np.array(g.original_hw),
                                    log_prior=lp, context_distances=context_dist,
                                    log_posterior=np.array([p['log_posterior'] for p in posterior]))
                save(self.out/'diagnostics'/f'{tag}.json', dict(source_ids=source_ids,
                     angles=list(range(0, 360, 45))*4, posterior=posterior, masks=masks,
                     scale_fit_path=str(scale_path.relative_to(self.out)), scale_fit_sha256=scale_hash, role=role))
                if role == 'test':
                    bm = self.old_maps[ds, name]
                    bp = OLD/bm['path']
                    assert sha(bp) == bm['sha256']
                    self.map_index.append(dict(dataset=ds, class_name=cl, image=name,
                         path=str(dest.relative_to(self.out)), sha256=sha(dest),
                         baseline_path=str(bp), baseline_sha256=bm['sha256'],
                         diagnostics_path=f'diagnostics/{tag}.json', diagnostics_sha256=sha(self.out/'diagnostics'/f'{tag}.json')))
                if qi == 19:
                    cal = [r for r in self.rows if r['dataset'] == ds and r['class_name'] == cl]
                    assert len(cal) == 20 and all(r['role'] == 'calibration' for r in cal)
                    self.thresholds[ck] = {a: float(np.quantile([r['scores'][a] for r in cal], .95, method='linear'))
                                           for a in self.c['arms']}
                    for a in BASE_ARMS:
                        assert abs(self.thresholds[ck][a]-read(OLD/'thresholds.json')[ck][a]) <= 1e-14
                    save(self.out/'thresholds.json', self.thresholds)
                    threshold_path = self.out/'class_thresholds'/f'{ds}_{cl}.json'
                    save(threshold_path, self.thresholds[ck])
                    threshold_hash = sha(threshold_path)
                if qi % 10 == 0:
                    save(self.out/'scores.json', self.rows)
                    save(self.out/'maps.json', self.map_index)
                    self.receipt('RUNNING')
                    print('PILOT', ck, qi+1, '/', len(s['test'])+20, 'views', self.views,
                          'seconds', round(time.monotonic()-self.start, 2), flush=True)
                del maps, detail, ld
            del hi, lo, classes, contexts
            torch.cuda.empty_cache()
        assert len(self.rows) == 459 and len(self.map_index) == 379
        save(self.out/'scores.json', self.rows)
        save(self.out/'maps.json', self.map_index)
        save(self.out/'assets.json', self.assets)
        for (ds, name), s in self.allowed.items():
            assert sha(data_path(ds, name)) == s['expected_assets'][name]['image_sha256']
        self.check()
        files = ['scores.json', 'thresholds.json', 'maps.json', 'assets.json', 'scales.json', 'contract.json']
        files += sorted(str(p.relative_to(self.out)) for folder in ['scales', 'class_thresholds']
                        for p in (self.out/folder).glob('*.json'))
        save(self.out/'score_seal.json', dict(status='SEALED_BEFORE_GT_EVALUATION', stage=self.c['stage'],
             files={p: sha(self.out/p) for p in files}, full_dino_views=self.views,
             stem_projection_views=self.stem_views, start_unix=self.start_unix,
             workflow_deadline_unix=self.start_unix+self.c['budget']['wall_seconds'],
             training_updates=0, test_normal=251, test_anomaly=128))

    def receipt(self, status, error=None):
        save(self.out/'run_receipt.json', dict(status=status, phase=self.phase, error=error,
             stage=self.c['stage'], full_dino_views=self.views, stem_projection_views=self.stem_views,
             forward_counts='attempted upper bound; interrupted calls charged',
             elapsed_seconds=time.monotonic()-self.start, scores=len(self.rows), test_maps=len(self.map_index),
             gpu_peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
             gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
             host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    run = None
    try:
        run = Run(a.output)
        run.official_qualification()
        run.native_qualification()
        run.pilot()
        run.receipt('SCORES_SEALED')
    except Exception:
        if run is not None:
            run.receipt('STOPPED', traceback.format_exc())
        elif a.output.is_dir():
            save(a.output/'bootstrap_failure.json', dict(status='BOOTSTRAP_STOPPED', error=traceback.format_exc(),
                                                        test_scoring_started=False))
        raise


if __name__ == '__main__':
    main()
