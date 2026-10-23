"""CPU safety and identity tests; no CUDA model construction."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('server_v2_rebuild_under_test', ROOT / 'scripts/crop_boundary_server_v2/rebuild_cache.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class RebuildTests(unittest.TestCase):
    def test_source_and_matrix(self):
        p, m = mod.source_check()
        self.assertEqual(p['seed_query_condition_records'], 4320)
        self.assertEqual(sum(r['class_name'] in mod.CLASSES for r in m['records']), 1440)

    def test_minimal_assets_exact(self):
        _, m = mod.source_check()
        assets = mod.required_assets(m)
        self.assertEqual(len(assets), 737)
        self.assertEqual(sum(v['bytes'] for v in assets.values()), 213443005)
        self.assertEqual(len([k for k in assets if k.startswith('rgb/')]), 534)
        self.assertNotIn('clean_baseline/candle.npz', assets)

    def test_reference_overlap_rejected(self):
        original_read = mod.read
        def changed_read(path):
            value = original_read(path)
            if Path(path) == mod.OLD / 'assets/manifest.json':
                value['classes']['capsules']['references']['17'][0] = value['classes']['capsules']['normal_fit'][0]
            return value
        with patch.object(mod, 'read', changed_read), self.assertRaisesRegex(RuntimeError, 'REFERENCE_OVERLAP'):
            mod.source_check()

    def test_seeds_changed_rejected(self):
        original_read = mod.read
        def changed_read(path):
            value = original_read(path)
            if Path(path) == mod.OLD / 'assets/manifest.json':
                value['seeds'] = [17]
            return value
        with patch.object(mod, 'read', changed_read), self.assertRaisesRegex(RuntimeError, 'K_SEEDS_CHANGED'):
            mod.source_check()

    def test_pinned_code_change_rejected(self):
        original_sha = mod.sha
        def changed_sha(path):
            return '0' * 64 if Path(path) == mod.OLD / 'geometry.py' else original_sha(path)
        with patch.object(mod, 'sha', changed_sha), self.assertRaisesRegex(RuntimeError, 'PIN_MISMATCH'):
            mod.source_check()

    def test_empty_assets_and_mps_only_fail_closed(self):
        env = dict(cuda_available=False, mps_available=True, nvidia_smi='MISSING',
                   packages={k: 'test' for k in ('numpy', 'scipy', 'pillow', 'opencv-python', 'torch', 'torchvision', 'scikit-learn')})
        with tempfile.TemporaryDirectory() as t, patch.object(mod, 'inspect_environment', lambda: env):
            report = mod.preflight(Path(t), Path(t))
        self.assertEqual(report['status'], 'BLOCKED')
        self.assertEqual(len(report['missing_files']), 737)
        self.assertIn('CUDA_GPU_REQUIRED_NO_CPU_OR_MPS_FALLBACK', report['blockers'])
        self.assertEqual(report['model_forward_calls'], 0)

    def test_run_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(RuntimeError, 'OUTPUT_EXISTS'):
            mod.run(Path(t), Path(t), 'GPU-test')

    def test_run_protected_output(self):
        with self.assertRaisesRegex(RuntimeError, 'PROTECTED_OUTPUT_PATH'):
            mod.run(Path('/tmp'), mod.ENTRY / 'must-never-exist-test', 'GPU-test')

    def test_no_silent_device_default(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaisesRegex(RuntimeError, 'SELECT_EXACT_GPU_UUID'):
            mod.run(Path(t), Path(t) / 'output', None)

    def check_normal_gate(self, corruption=None):
        import numpy as np
        from types import SimpleNamespace
        c, seed = 'capsules', 17
        prior_dir = mod.OLD / 'groups' / f'{c}_s{seed}'
        rows = mod.read(prior_dir / 'index.json')[:100]
        def score_group(directory, *args):
            scores = mod.read(prior_dir / 'scores.json')[:100]
            params = mod.read(prior_dir / 'parameters.json')
            if corruption == 'score':
                scores[0]['scores']['HiFusion'] += .001
            if corruption == 'threshold':
                params['arms']['HiFusion']['threshold'] += .001
            mod.save(directory / 'scores.json', scores)
            mod.save(directory / 'parameters.json', params)
        old = SimpleNamespace(save=mod.save, score_group=score_group,
                              core=SimpleNamespace(ARMS=('W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion')))
        with tempfile.TemporaryDirectory() as t:
            return mod.normal_score_parity(old, Path(t), c, seed, rows,
                                           np.zeros((100, 3, 2, 2), np.float32), np.zeros(100), {})

    def test_normal_gate_matching_anchor(self):
        r = self.check_normal_gate()
        self.assertEqual(r['score_max_error'], 0.)
        self.assertEqual(r['decision_mismatches'], 0)

    def test_normal_gate_rejects_score_drift(self):
        with self.assertRaisesRegex(RuntimeError, 'NORMAL_SCORE_PARITY_FAILED'):
            self.check_normal_gate('score')

    def test_normal_gate_rejects_threshold_drift(self):
        with self.assertRaisesRegex(RuntimeError, 'NORMAL_SCORE_PARITY_FAILED'):
            self.check_normal_gate('threshold')

    def test_array_and_forward_budget(self):
        budget = mod.read(mod.PROTOCOL)['budget']
        self.assertEqual(budget['rawmaps_payload_bytes'], 4320 * 3 * 448 * 448 * 4)
        self.assertEqual(budget['total_forward_images'], 1440 * 9 + 24 * 72 + 4)
        self.assertGreater(budget['minimum_free_output_bytes'], budget['rawmaps_payload_bytes'] + budget['normal_parity_maps_payload_bytes'])


class ServerV2Tests(unittest.TestCase):
    def test_headless_opencv_metadata_is_supported(self):
        def version(name):
            if name == 'opencv-python':
                raise mod.importlib.metadata.PackageNotFoundError(name)
            return 'test-headless' if name == 'opencv-python-headless' else 'test'
        with patch.object(mod.importlib.metadata, 'version', version):
            versions, distributions = mod.package_metadata()
        self.assertEqual(versions['opencv-python'], 'test-headless')
        self.assertEqual(distributions['opencv-python'], 'opencv-python-headless')

    def test_shared_gpu_lock_busy_fails_without_override(self):
        import fcntl
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'gpu.lock'
            with path.open('a') as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(mod, 'open', lambda *args: path.open('a'), create=True):
                    with self.assertRaisesRegex(RuntimeError, 'GPU_RESOURCE_LOCK_BUSY'):
                        mod.acquire_gpu_lock('GPU-test')
                # The original owner remains locked after the rejected acquire.
                with path.open('a') as another:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_import_smoke_failure_is_not_ready(self):
        from types import SimpleNamespace
        result = SimpleNamespace(returncode=1, stdout='', stderr='test missing dependency')
        with patch.object(mod.subprocess, 'run', return_value=result) as call:
            receipt = mod.cpu_import_smoke(Path('/tmp'))
        self.assertEqual(receipt['status'], 'FAIL')
        self.assertEqual(receipt['model_forward_calls'], 0)
        self.assertEqual(call.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(call.call_args.kwargs['env']['PYTHONDONTWRITEBYTECODE'], '1')

    def test_frozen_import_origins_and_final_audit(self):
        import os
        before = os.environ.get('CUDA_VISIBLE_DEVICES')
        with tempfile.TemporaryDirectory() as td:
            old = mod.load_frozen(Path(td))
            audit = mod.load_numerical_audit()
            self.assertEqual(old.ROOT, Path(td))
            self.assertEqual(old.core.ROOT, Path(td))
            self.assertEqual(Path(old.core.__file__).resolve(), (mod.OLD / 'pilot_core.py').resolve())
        self.assertEqual(audit.RAW_EPS, 2e-5)
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), before)

    def test_input_hash_mapping_corruption_rejected(self):
        read = mod.read
        def altered(path):
            value = read(path)
            if Path(path) == mod.PROTOCOL:
                value['input_files']['assets/clean_baseline/capsules.npz'] = '0' * 64
            return value
        with patch.object(mod, 'read', altered), self.assertRaisesRegex(RuntimeError, 'FROZEN_INPUT_IDENTITIES_CHANGED'):
            mod.source_check()

    def test_legacy_small_iqr_parity_uses_raw_propagation(self):
        # A permitted 1e-6 raw error is amplified beyond old2e-4 after IQR.
        # This is a numerical fixture, never a reported dataset metric.
        import numpy as np
        audit = mod.load_numerical_audit()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); directory = root / 'groups/capsules_s17'; directory.mkdir(parents=True)
            (root / 'assets/clean_baseline').mkdir(parents=True)
            ids = ['synthetic/' + str(i) for i in range(101)]
            values = np.asarray([.1 + i * 1e-5 for i in range(100)] + [.2], np.float32)
            # Simulate already masked constant native maps and cached render maxima.
            grids = np.broadcast_to(values[None, :, None, None], (3, 101, 32, 32)).copy()
            old_scalar = np.column_stack((values.astype(float), values.astype(float)))
            median, scale = audit.fit(old_scalar[:50])
            old_p = ((old_scalar - median) / scale).max(axis=1)
            np.savez(root / 'assets/clean_baseline/capsules.npz', images=np.asarray(ids), seeds=np.asarray([17,29,43]),
                     nativeAD=grids, historical_ad=np.tile(values.astype(float),(3,1)),
                     historical_map_max=np.tile(values.astype(float),(3,1)), historical_ad_p=np.tile(old_p,(3,1)))
            raw = np.broadcast_to(values[:,None,None,None],(101,3,2,2)).copy()
            raw[-1] -= np.float32(1e-6)
            native = raw[:,0,0,0].astype(float)
            new_scalar = np.column_stack((native, native))
            mn, sn = audit.fit(new_scalar[:50]); new_p = ((new_scalar-mn)/sn).max(axis=1)
            rows = [dict(image=im,class_name='capsules',seed=17,condition='clean',
                         group='normal_fit' if i<50 else 'normal_threshold' if i<100 else 'test') for i,im in enumerate(ids)]
            scores = [dict(**row,scores={'AD_P':float(new_p[i])}) for i,row in enumerate(rows)]
            np.save(directory/'rawmaps.npy',raw); np.save(directory/'native_top.npy',native)
            mod.save(directory/'index.json',rows); mod.save(directory/'scores.json',scores)
            mod.save(directory/'parameters.json',{'arms':{'AD_P':{'threshold':float(np.sort(new_p[50:100])[48])}}})
            basepath=root/'assets/clean_baseline/capsules.npz'
            mod.save(root/'protocol.json',{'input_files':{'assets/clean_baseline/capsules.npz':mod.sha(basepath)}})
            files=('rawmaps.npy','native_top.npy','index.json','scores.json','parameters.json')
            mod.save(directory/'score_receipt.json',{'status':'SCORES_SEALED','protocol_sha256':mod.sha(root/'protocol.json'),
                                                   'artifacts':{n:mod.sha(directory/n) for n in files}})
            with np.load(basepath,allow_pickle=False) as base:
                result=audit.clean_adp_parity(17,rows,directory,base,dict(zip(ids,range(len(ids)))))
            self.assertGreater(result['score_max_error'],2e-4)
            self.assertEqual(result['decision_mismatches'],0)
            self.assertEqual(result['propagated_audit']['status'],'PASS_PROPAGATED_NUMERICAL_PARITY')


if __name__ == '__main__':
    unittest.main()
