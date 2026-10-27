"""Contract checks for shared timing without importing CUDA or model packages."""
from copy import deepcopy
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts/mvtec_ad/benchmark_shared.py'
spec = importlib.util.spec_from_file_location('shared_benchmark', PATH)
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
audit_spec = importlib.util.spec_from_file_location('shared_audit', PATH.with_name('summarize_efficiency.py'))
summary = importlib.util.module_from_spec(audit_spec)
audit_spec.loader.exec_module(summary)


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

    def test_full_audit_rejects_missing_and_out_of_tolerance_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = {'stages': shared.STAGES, 'samples': {str(c): list(range(8)) for c in range(15)},
                 'runner_sha256': 'wrapper', 'frozen_engine_sha256': shared.ENGINE_SHA,
                 'model_forward_limit': 7890, 'max_wall_seconds': 2700,
                 'max_gpu_allocated_bytes': 6 * 1024 ** 3, 'score_and_map_tolerance': 2e-5}
            shared.save(root / 'protocol.json', p)
            shared.save(root / 'execution.json', dict(status='COMPLETE', measurement_mode='shared',
                isolated=False, model_forwards=7890, runner_sha256='wrapper', elapsed_seconds=3,
                protocol_sha256=hashlib.sha256((root / 'protocol.json').read_bytes()).hexdigest()))
            for method, track in shared.STAGES:
                rows = []
                for cls in p['samples']:
                    for k in [1, 2, 4, 8] if method == 'ad' else [None]:
                        cid = f'{method}_{track}' + (f'_k{k}_s17' if k else '')
                        samples = [dict(image=i % 8, repetition=i // 8, sample_index=i % 8,
                            e2e_seconds=.01, formal_score_abs_error=0., formal_map_max_abs_error=0.,
                            gpu_peak_bytes=100, mask_disagreements=0,
                            feature_or_reconstruction_seconds=None, scoring_kernel_seconds=None,
                            scoring_and_map_seconds=.005, registration_seconds=0) for i in range(24)]
                        rows.append(dict(configuration=cid, class_name=cls, samples=samples,
                            summary={'mean_e2e_ms': 10., 'p95_e2e_ms': 10.}, bank_bytes=0,
                            bank_items=0, model_load_seconds=0., class_model_load_seconds=0.,
                            bank_build_seconds=0., reference_encoder_seconds=0.))
                shared.save(root / f'benchmark_{method}_{track}.json', dict(status='COMPLETE',
                    measurement_mode='shared', isolated=False, repetitions=3,
                    shared_runner_sha256='wrapper', runner_sha256=shared.ENGINE_SHA,
                    frozen_engine_sha256=shared.ENGINE_SHA, results=rows))
            snapshot = {'gpu_csv': 'GPU, UUID, driver, 100, 10, 90, 1, 2, 3', 'other_compute_processes': []}
            (root / 'resources.jsonl').write_text((json.dumps(snapshot) + '\n') * 2)
            result = summary.audit(root, root / 'protocol.json', root / 'audit')
            self.assertEqual(result['class_configurations'], 195)
            file = root / 'benchmark_template_common448.json'
            value = shared.read(file)
            value['results'][0]['samples'][0]['formal_map_max_abs_error'] = 2.1e-5
            shared.save(file, value)
            with self.assertRaises(AssertionError):
                summary.audit(root, root / 'protocol.json', root / 'bad')
            value['results'][0]['samples'][0]['formal_map_max_abs_error'] = 0
            value['results'][0]['samples'].pop()
            shared.save(file, value)
            with self.assertRaises(AssertionError):
                summary.audit(root, root / 'protocol.json', root / 'incomplete')


if __name__ == '__main__':
    unittest.main()
