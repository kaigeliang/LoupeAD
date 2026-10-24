"""Synthetic-only checks. No real test scores or images are read."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import extract_rank_error_maps as m


class ExtractorTests(unittest.TestCase):
    def test_top_count(self):
        a = np.arange(448 * 448, dtype=np.float32).reshape(448, 448)
        top, maximum = m.readout(a)
        self.assertEqual(top, np.arange(a.size - 2007, a.size).mean())
        self.assertEqual(maximum, a.size - 1)

    def test_top_ties_float64(self):
        a = np.ones(448 * 448, dtype=np.float32)
        a[:2000] = np.float32(.1)
        self.assertEqual(m.readout(a), (1., 1.))
        values = np.array([1., 1., 1.0000001192092896], dtype=np.float32)
        self.assertEqual(m.readout(values, 2)[0], values.astype(np.float64)[1:].mean())

    def test_bad_readout(self):
        with self.assertRaises(ValueError): m.readout(np.array([1., np.nan]), 1)
        with self.assertRaises(ValueError): m.readout(np.array([1.]), 2)

    def test_rank_strict_tie(self):
        a = np.arange(50., dtype=float)
        a[-1] = 48
        self.assertEqual(m.rank49(a), 48)
        self.assertEqual(int((a > m.rank49(a)).sum()), 0)
        a[-1] = 49
        self.assertEqual(int((a > m.rank49(a)).sum()), 1)

    def test_degenerate_fit(self):
        with self.assertRaises(ValueError): m.robust_fit(np.ones(50))
        with self.assertRaises(ValueError): m.rank49(np.ones(49))

    def test_diagonal_eight_connected_and_strict_hit(self):
        gt = np.eye(2, dtype=np.uint8)
        maps = {'H': np.array([[1., 0.], [0., 2.]])}
        rows = m.component_rows(gt, maps, {'H': 1.})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['area'], 2)
        self.assertEqual(rows[0]['hits'], {'H': 1})
        self.assertEqual(rows[0]['coverage'], {'H': .5})

    def test_small_boundary(self):
        gt = np.zeros((16, 32), dtype=np.uint8)
        gt[:14, :14] = 1
        gt[:14, 17:31] = 1
        gt[14, 17] = 1
        rows = m.component_rows(gt, {'W':gt.astype(float)}, {'W':.5})
        self.assertEqual([(r['area'], r['small']) for r in rows], [(196, True), (197, False)])

    def test_zero_mask(self):
        z = np.zeros((3, 3), dtype=np.uint8)
        self.assertEqual(m.component_rows(z, {'W':z.astype(float)}, {'W':0.}), [])

    def test_float32_fusion(self):
        raw = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
        scales = {'W':{'iqr':.21}, 'H':{'iqr':.31}, 'L':{'iqr':.41}}
        out = m.make_maps(raw, scales)
        self.assertEqual(out['HF'].dtype, np.float32)
        np.testing.assert_array_equal(out['HF'], (.5*raw[0]/.21 + .5*raw[1]/.31).astype(np.float32))

    def test_protocol_binding_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            path = root / 'protocol.json'
            plan = dict(version='rank-error-bridge-v1', scope=dict(classes=list(m.CLASSES),
                seeds=list(m.SEEDS), conditions=list(m.CONDITIONS), unique_test_images=960,
                normal_fit_per_class=50, normal_threshold_per_class=50, K=4),
                compute=dict(device='CPU only', threads=1, new_gpu_jobs=0,
                             source_root=str(root), max_wall_seconds=7200))
            m.write(path, plan)
            self.assertEqual(m.validate_protocol(path, m.sha(path), root), plan)
            with self.assertRaises(ValueError): m.validate_protocol(path, '0'*64, root)
            plan['compute']['max_wall_seconds'] = 7201
            m.write(path, plan)
            with self.assertRaises(ValueError): m.validate_protocol(path, m.sha(path), root)

    def test_stream_json_and_safe_binding(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            stream = m.JsonArray(p/'rows.json.gz')
            stream.add({'x':1}); stream.add({'x':2}); stream.close()
            with gzip.open(p/'rows.json.gz', 'rt') as f: self.assertEqual(json.load(f), [{'x':1},{'x':2}])
            verified = {}
            m.verify_files(p, {'rows.json.gz':m.sha(p/'rows.json.gz')}, verified)
            with self.assertRaises(ValueError): m.verify_files(p, {'rows.json.gz':'0'*64}, {})
            with self.assertRaises(ValueError): m.safe_file(p, '../missing')


if __name__ == '__main__':
    unittest.main()
