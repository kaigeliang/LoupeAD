"""Regression tests for complete-cohort export, geometry and authorization seals."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import export_context_normal_features as export

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'


def config(root):
    sources = {}
    for name, rel in [('crop6_protocol', 'protocol.json'), ('manifest', 'resources/manifest.json'),
                      ('inventory', 'resources/source_inventory.json'), ('geometry', 'geometry.py')]:
        path = EVIDENCE / rel
        sources[name] = {'path': str(path), 'sha256': export.sha(path)}
    return dict(schema=export.SCHEMA, exporter_sha256=export.sha(export.__file__),
                authorization={'gpu_export': False}, sources=sources,
                normal_bundle={'path': str(root / 'baseline/bundle.json'), 'sha256': '0' * 64},
                cpu={'threads': 1, 'max_wall_seconds': 60, 'min_free_disk_bytes': 0}, gpu_resources=None)


def gpu_config(root):
    result = config(root)
    result['authorization']['gpu_export'] = True
    result['gpu_resources'] = dict(gpu_uuid='GPU-unit-test', batch_size=4, max_memory_fraction=.1,
        max_allocated_bytes=1024**3, allow_shared_gpu=False, cpu_threads=1,
        stage_timeout_seconds={'parity': 30, 'export': 30})
    return result


class ExportBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def protocol(self, cfg=None):
        path = self.root / 'protocol.json'
        path.write_text(json.dumps({'schema': 'context-normal-experiment-v1',
                                    'feature_export': cfg or config(self.root)}))
        return path

    def args(self, path, stage=None):
        values = ['--protocol', str(path), '--protocol-sha256', export.sha(path),
                  '--repo-root', str(ROOT), '--source-root', str(self.root / 'missing-source'),
                  '--output', str(self.root / 'output')]
        return values if stage is None else ['--stage', stage] + values

    def context(self):
        path = self.protocol()
        return export.load_context(path, export.sha(path), ROOT, self.root / 'missing-source')

    def test_import_and_default_plan_never_load_torch_or_read_rgb(self):
        path = self.protocol()
        code = ('import sys; import export_context_normal_features as e; '
                'assert "torch" not in sys.modules; '
                'assert e.main(' + repr(self.args(path)) + ') == 0; '
                'assert "torch" not in sys.modules; assert "PIL.Image" not in sys.modules')
        subprocess.run([sys.executable, '-B', '-c', code], cwd=Path(export.__file__).parent, check=True,
                       capture_output=True, text=True)
        receipt = export.read(self.root / 'output/receipt.json')
        self.assertEqual(receipt['status'], 'PLAN_COMPLETE_NOT_PREFLIGHT')
        self.assertEqual(receipt['new_encoder_forwards'], 0)
        self.assertFalse(receipt['test_rgb_or_features_read'])
        self.assertFalse((self.root / 'missing-source').exists())
        self.assertFalse((self.root / 'baseline').exists())

    def test_full_cohort_is_seed_deduplicated_and_label_alarm_independent(self):
        context = self.context()
        manifest = context['manifest']
        class Poison(dict):
            def __getitem__(self, key):
                if key in ('records', 'labels', 'GT', 'alarms', 'witnesses'):
                    raise AssertionError('Selection read forbidden labels/GT/alarms')
                return super().__getitem__(key)
        rows, parity = export.cohort(Poison(manifest), context['original'])
        self.assertEqual(len(rows), 3840)
        self.assertEqual(len({(r['image_id'], r['condition']) for r in rows}), 3840)
        self.assertEqual(len({r['image_id'] for r in rows}), 960)
        self.assertTrue(all(r['seeds'] == [17, 29, 43] for r in rows))
        self.assertEqual([r['image_id'] for r in parity],
                         [image for cls in export.CLASSES for image in sorted(manifest['classes'][cls]['normal_fit'])[:2]])
        self.assertTrue(all(set(r) == {'image_id', 'class_name', 'condition', 'seeds', 'source_image_file_sha256'} for r in rows))

    def test_cohort_rejects_filtering_duplicates_and_role_overlap(self):
        context = self.context()
        for kind in ('filtered', 'duplicate', 'normal_overlap'):
            manifest = copy.deepcopy(context['manifest'])
            ids = manifest['classes']['candle']['test']
            if kind == 'filtered':
                ids.pop()
            elif kind == 'duplicate':
                ids[-1] = ids[0]
            else:
                ids[0] = manifest['classes']['candle']['normal_fit'][0]
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'test membership'):
                export.cohort(manifest, context['original'])

    def test_exact_budget_includes_npy_headers_and_separate_parity(self):
        import io
        stream = io.BytesIO()
        array = np.zeros(export.SHAPE, dtype=np.float32)
        np.save(stream, array, allow_pickle=False)
        result = export.budget()
        self.assertEqual(result['feature_payload_bytes'], 24159191040)
        self.assertEqual(result['npy_files_bytes'], len(stream.getvalue()) * 3840)
        self.assertEqual(result['npy_header_bytes_per_array'], 128)
        self.assertEqual(result['total_future_encoder_views'], 15408)
        self.assertEqual(result['test_encoder_views'], 15360)
        self.assertEqual(result['parity_encoder_views'], 48)

    def test_gpu_false_or_missing_cli_reject_before_helper_or_source_loading(self):
        for protocol_permission, cli_permission in ((False, False), (False, True), (True, False)):
            for stage in ('parity', 'export'):
                cfg = gpu_config(self.root)
                cfg['authorization']['gpu_export'] = protocol_permission
                path = self.protocol(cfg)
                args = self.args(path, stage) + (['--authorize-gpu-export'] if cli_permission else [])
                with self.subTest(protocol=protocol_permission, cli=cli_permission, stage=stage):
                    with mock.patch.object(export, 'frozen_helper', side_effect=AssertionError('helper loaded')):
                        with self.assertRaisesRegex(ValueError, 'not authorized'):
                            export.main(args)
                self.assertFalse((self.root / 'output').exists())

    def test_cpu_stages_reject_gpu_flags_and_unbounded_resources(self):
        cfg = config(self.root)
        for stage in ('plan', 'preflight'):
            with self.assertRaisesRegex(ValueError, 'GPU flags'):
                export.validate_authorization(cfg, stage, True, False)
        for key, bad in [('threads', 2), ('max_wall_seconds', float('inf')), ('min_free_disk_bytes', -1)]:
            cfg = config(self.root); cfg['cpu'][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                export.validate_authorization(cfg, 'plan', False, False)
        cfg = gpu_config(self.root); cfg['gpu_resources']['cpu_threads'] = 2
        with self.assertRaisesRegex(ValueError, 'CPU thread'):
            export.validate_authorization(cfg, 'export', True, False)

    def test_protocol_source_and_helper_tamper_rejected(self):
        path = self.protocol()
        with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
            export.load_context(path, '0' * 64, ROOT, self.root)
        cfg = config(self.root); cfg['sources']['manifest']['sha256'] = '0' * 64
        path = self.protocol(cfg)
        with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
            export.load_context(path, export.sha(path), ROOT, self.root)
        with mock.patch.object(export, 'HELPER_SHA', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
                export.frozen_helper()

    def test_missing_source_and_symlink_escape_rejected(self):
        with self.assertRaisesRegex(ValueError, 'missing source'):
            export.verify_file(self.root / 'missing', '0' * 64)
        outside = self.root / 'outside'; outside.write_text('x')
        inside = self.root / 'inside'; inside.mkdir(); (inside / 'link').symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            export.source_file(inside, 'link', [inside])
        with self.assertRaisesRegex(ValueError, 'unsafe relative'):
            export.source_file(inside, '../outside', [inside])

    def test_missing_parity_receipt_cannot_construct_encoder(self):
        path = self.protocol(gpu_config(self.root))
        helper = export.frozen_helper()
        with mock.patch.object(helper, 'Encoder') as encoder, \
             mock.patch.object(export.shutil, 'disk_usage', return_value=mock.Mock(free=1 << 40)), \
             mock.patch.object(export, 'frozen_helper', return_value=helper), \
             mock.patch.object(export, 'geometry_module', return_value=None), \
             mock.patch.object(export, 'reauthenticate_preflight', return_value=({}, {'preflight_manifest_sha256': 'a' * 64})):
            code = export.main(self.args(path, 'export') + ['--authorize-gpu-export', '--preflight-receipt-sha256', 'b' * 64])
        self.assertEqual(code, 1)
        encoder.assert_not_called()
        failure = export.read(self.root / 'output/failure.json')
        self.assertIn('PASS_PARITY receipt required', failure['error'])
        self.assertTrue(failure['partial_output_preserved'])
        self.assertFalse(failure['automatic_retry'])

    def test_insufficient_disk_cannot_construct_encoder(self):
        path = self.protocol(gpu_config(self.root))
        helper = export.frozen_helper()
        with mock.patch.object(helper, 'Encoder') as encoder, \
             mock.patch.object(export.shutil, 'disk_usage', return_value=mock.Mock(free=0)), \
             mock.patch.object(export, 'frozen_helper', return_value=helper):
            code = export.main(self.args(path, 'export') + ['--authorize-gpu-export', '--preflight-receipt-sha256', 'b' * 64])
        self.assertEqual(code, 1)
        encoder.assert_not_called()
        failure = export.read(self.root / 'output/failure.json')
        self.assertIn('insufficient free disk/reserve', failure['error'])


    def test_export_runtime_drift_rejected_before_first_test_forward(self):
        versions = dict(python='3.x', numpy='1.x', Pillow='10.x', opencv='4.x',
                        torch='2.x', cuda='12.x', cudnn=90000)
        cfg = gpu_config(self.root)
        path = self.protocol(cfg)
        context = export.load_context(path, export.sha(path), ROOT, self.root / 'missing-source')
        parity_rows = [dict(**r, baseline_H={'payload_sha256': 'b' * 64})
                       for r in context['plan']['parity_images']]
        parity = dict(status='PASS_PARITY', atol=2e-5, rtol=0, encoder_views=48,
            images=[dict(image_id=r['image_id'], class_name=r['class_name'],
                         max_abs_error=0., baseline_payload_sha256='b' * 64,
                         new_payload_sha256='c' * 64) for r in parity_rows])
        parity_dir = self.root / 'parity'; parity_dir.mkdir()
        export.write(parity_dir / 'parity.json', parity)
        for kind in ('same', 'changed', 'missing'):
            prior = dict(runtime_versions=dict(versions), preflight_receipt_sha256='d' * 64,
                         preflight_manifest_sha256='e' * 64,
                         parity_sha256=export.sha(parity_dir / 'parity.json'))
            if kind == 'missing': prior.pop('runtime_versions')
            observed = dict(versions)
            if kind == 'changed': observed['torch'] = 'changed'
            encoder = mock.Mock(versions=observed, views=0)
            helper = export.frozen_helper()
            args = self.args(path, 'export') + ['--authorize-gpu-export',
                '--preflight-receipt-sha256', 'd' * 64,
                '--parity-receipt', str(parity_dir / 'receipt.json'),
                '--parity-receipt-sha256', 'f' * 64]
            output = self.root / ('runtime-' + kind)
            args[args.index('--output') + 1] = str(output)
            with self.subTest(kind=kind), \
                 mock.patch.object(export.shutil, 'disk_usage', return_value=mock.Mock(free=1 << 40)), \
                 mock.patch.object(export, 'frozen_helper', return_value=helper), \
                 mock.patch.object(helper, 'Encoder', return_value=encoder), \
                 mock.patch.object(export, 'geometry_module', return_value=None), \
                 mock.patch.object(export, 'reauthenticate_preflight', return_value=(
                     {'parity_images': parity_rows}, {'preflight_manifest_sha256': 'e' * 64})), \
                 mock.patch.object(export, 'checked_receipt', return_value=prior), \
                 mock.patch.object(export, 'export_arrays', side_effect=RuntimeError('export-loop-reached')) as dispatch:
                self.assertEqual(export.main(args), 1)
                failure = export.read(output / 'failure.json')
                if kind == 'same':
                    dispatch.assert_called_once()
                    self.assertEqual(failure['error'], 'export-loop-reached')
                else:
                    dispatch.assert_not_called()
                    self.assertIn('runtime differs', failure['error'])
                encoder.encode.assert_not_called()


class GeometryParityTests(unittest.TestCase):
    def test_all_four_conditions_match_pinned_native_load_views(self):
        helper = export.frozen_helper()
        geometry = helper.load_geometry(EVIDENCE / 'geometry.py')
        from PIL import Image
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'assets/rgb').mkdir(parents=True)
            for h, w in ((101, 173), (224, 224)):
                original = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(original).save(root / 'assets/rgb/sample.png')
                for condition in export.CONDITIONS:
                    _, expected, _, wh = geometry.load_views(root, 'sample.png', condition)
                    got, record = export.h_views(original, condition, geometry)
                    with self.subTest(shape=(h, w), condition=condition):
                        self.assertEqual(record['native_wh'], list(wh))
                        self.assertEqual(record['canvas_boxes'], [list(b) for b in geometry.canvas_boxes(w, h)])
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(got, expected)))
                        self.assertEqual(record['view_payload_sha256'], helper.view_hashes(expected))
            self.assertNotIn('torch', sys.modules)

    def test_normal_geometry_and_view_hash_must_match(self):
        helper = export.frozen_helper(); geometry = helper.load_geometry(EVIDENCE / 'geometry.py')
        _, record = export.h_views(np.zeros((101, 173, 3), np.uint8), 'clean', geometry)
        baseline = {'geometry': record, 'views': record['view_payload_sha256']}
        export.compare_baseline_geometry(record, baseline)
        changed = copy.deepcopy(record); changed['view_payload_sha256'][0] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'view hash'):
            export.compare_baseline_geometry(changed, baseline)
        changed = copy.deepcopy(record); changed['boxes_canvas_half_open'][0][0] += 1
        with self.assertRaisesRegex(ValueError, 'geometry'):
            export.compare_baseline_geometry(changed, baseline)

    def test_numerical_parity_zero_relative_tolerance_and_no_test_features(self):
        helper = export.frozen_helper()
        unit = np.zeros(export.SHAPE, dtype=np.float32); unit[..., 0] = 1
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); np.save(root / 'normal.npy', unit)
            rows = [dict(image_id='normal' + str(i), class_name='synthetic', condition='clean',
                         baseline_H={'path': 'normal.npy', 'payload_sha256': export.payload_sha(unit)}) for i in range(12)]
            class FakeEncoder:
                views = 0
                def __init__(self, value): self.value = value
                def encode(self, views): self.views += 4; return self.value.copy()
            context = {'normal_path': root / 'bundle.json'}
            with mock.patch.object(export, 'verify_view_record', return_value=[None] * 4):
                got = export.numerical_parity(context, {'parity_images': rows}, helper, None, FakeEncoder(unit))
                self.assertEqual(got['status'], 'PASS_PARITY')
                self.assertEqual(got['encoder_views'], 48)
                export.validate_parity_result(got, {'parity_images': rows})
                for change in ('image_id', 'atol', 'nonfinite'):
                    bad = copy.deepcopy(got)
                    if change == 'image_id': bad['images'][0]['image_id'] = 'wrong-normal'
                    elif change == 'atol': bad['atol'] = 1e-3
                    else: bad['images'][0]['max_abs_error'] = float('nan')
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        export.validate_parity_result(bad, {'parity_images': rows})
                shifted = unit.copy(); shifted[..., 1] = 3e-5
                with self.assertRaisesRegex(ValueError, 'numerical parity failed'):
                    export.numerical_parity(context, {'parity_images': rows}, helper, None, FakeEncoder(shifted))


if __name__ == '__main__':
    unittest.main()
