"""CPU safety and identity tests; no CUDA model construction."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('crop_rebuild_under_test', ROOT / 'scripts/crop_boundary_b/rebuild_cache.py')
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


if __name__ == '__main__':
    unittest.main()
