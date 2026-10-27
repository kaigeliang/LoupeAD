"""Contract checks for shared timing without importing CUDA or model packages."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts/mvtec_ad/benchmark_shared.py'
spec = importlib.util.spec_from_file_location('shared_benchmark', PATH)
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


class SharedTimingContract(unittest.TestCase):
    def test_original_sample_identity_and_three_pass_budget(self):
        manifest = {'classes': {str(i): {'test': list(range(80))} for i in range(15)}}
        samples = shared.selected_samples(manifest)
        self.assertEqual(samples['0'], [0, 11, 22, 33, 45, 56, 67, 79])
        self.assertEqual(15 * 13 * 8 * 3, 4680)
        self.assertEqual(3600 + 15 * (8 + 1 + 2) * (2 + 8 * 3), shared.FORWARD_LIMIT)

    def test_records_cannot_claim_isolation_or_eight_total_measurements(self):
        row = {'memory': 'isolated configured bank', 'images_per_class_config': 8,
               'results': [{'samples': [{'image': str(i % 8)} for i in range(24)]}]}
        result = shared.measurement_record(deepcopy(row), 'wrapper')
        self.assertFalse(result['isolated'])
        self.assertEqual(result['measurement_mode'], 'shared')
        self.assertEqual(result['images_per_class_config'], 24)
        self.assertEqual([s['repetition'] for s in result['results'][0]['samples']],
                         [0] * 8 + [1] * 8 + [2] * 8)
        self.assertNotIn('isolated', result['memory'])

    def test_incomplete_measurement_cannot_be_published(self):
        with self.assertRaises(AssertionError):
            shared.measurement_record({'results': [{'samples': [{}] * 23}]}, 'wrapper')

    def test_frozen_engine_identity_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'engine.py'
            file.write_text("raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError, 'FROZEN_ENGINE_CHANGED'):
                shared.load_engine(file)


if __name__ == '__main__':
    unittest.main()
