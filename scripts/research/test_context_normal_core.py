"""CPU synthetic regressions: no dataset or model access."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import unittest
import numpy as np
import context_normal_core as c


def grid():
    a = np.zeros((4, 32, 32, 384), np.float32)
    a[..., 0] = 1
    return a


def batch(contexts, centers, cells=None):
    n = len(contexts)
    x, y = np.zeros((n, 1536), np.float32), np.zeros((n, 384), np.float32)
    x[:, :2], y[:, :2] = contexts, centers
    cells = np.array([[0, 2, 2 + i] for i in range(n)] if cells is None else cells, np.int32)
    return c.TokenBatch(cells, x, y, np.ones(n, bool), ['valid'] * n, np.ones(n, bool))


class CoreTests(unittest.TestCase):
    def test_sector_partition_center_exclusion_and_unit_descriptor(self):
        offsets = [p for s in c.SECTORS for p in s]
        self.assertEqual(len(set(offsets)), 16)
        self.assertTrue(all(max(abs(y), abs(x)) == 2 for y, x in offsets))
        self.assertEqual(c.SECTORS[0], ((-2, -2), (-2, -1), (-2, 0), (-2, 1)))
        a = grid(); x = c.describe_tokens(a, [[0, 10, 10]])
        a[0, 10, 10] = 0; a[0, 10, 10, 1] = 1
        y = c.describe_tokens(a, [[0, 10, 10]])
        np.testing.assert_array_equal(x.context, y.context)
        self.assertEqual(float(np.linalg.norm(y.context)), 1)
        self.assertNotEqual(float(x.center[0, 0]), float(y.center[0, 0]))

    def test_full_ring_edges_and_no_half_ring(self):
        a = grid(); out = c.describe_tokens(a, [[0, 2, 2], [3, 29, 29], [1, 1, 15], [2, 30, 15]])
        self.assertEqual(out.valid.tolist(), [True, True, False, False])
        self.assertEqual(out.reasons[2:], ['incomplete_ring', 'incomplete_ring'])
        self.assertEqual(c.complete_cells().shape, (3136, 3))

    def test_zero_sector_and_nonfinite_input(self):
        a = grid()
        for i, (dy, dx) in enumerate(c.SECTORS[0]):
            a[0, 10 + dy, 10 + dx, 0] = 1 if i < 2 else -1
        x = c.describe_tokens(a, [[0, 10, 10]])
        self.assertFalse(x.valid[0]); self.assertEqual(x.reasons, ['zero_sector_norm'])
        a[0, 8, 8, 0] = np.nan
        self.assertEqual(c.describe_tokens(a, [[0, 10, 10]]).reasons, ['nonfinite_input'])

    def test_context_does_not_reroute_after_bad_center(self):
        q = batch([[1, 0]], [[1, 0]])
        a = c.DonorImage('a', 'a', batch([[1, 0], [.8, .6]], [[-1, 0], [1, 0]]))
        b = c.DonorImage('b', 'b', batch([[1, 0]], [[1, 0]]))
        z = c.DonorImage('z', 'z', batch([[.6, .8]], [[1, 0]]))
        m = c.search_two(q, [z, b, a])
        self.assertEqual([x['image_id'] for x in m.donors[0]], ['a', 'b'])
        self.assertEqual(m.donors[0][0]['col'], 2)
        self.assertEqual(m.R[0], 2)
        self.assertFalse(c.supported(m, dict(t_ctx=0, t_ctr=0))[0])
        center = c.search_two(q, [a, b, z], mode='center')
        self.assertEqual(center.donors[0][0]['col'], 3)
        self.assertEqual(center.R[0], 0)

    def test_per_image_then_group_then_two_and_fixed_ties(self):
        q = batch([[1, 0]], [[1, 0]])
        a = c.DonorImage('a', 'g', batch([[1, 0], [1, 0]], [[1, 0], [1, 0]], [[1, 3, 3], [0, 29, 29]]))
        b = c.DonorImage('b', 'g', batch([[1, 0]], [[1, 0]]))
        d = c.DonorImage('d', 'h', batch([[1, 0]], [[1, 0]]))
        m = c.search_two(q, lambda: iter([d, b, a]))
        self.assertEqual([x['image_id'] for x in m.donors[0]], ['a', 'd'])
        self.assertEqual(m.donors[0][0]['tile'], 0)
        m = c.search_two(q, [a, b, d], exclude_group='g')
        self.assertFalse(m.valid[0]); self.assertEqual(m.reasons, ['fewer_than_two_donor_groups'])

    def test_known_group_union_is_transitive_and_unknown_stays_id(self):
        rows = [dict(image_id='a', source_image_file_sha256='x'),
                dict(image_id='b', source_image_file_sha256='x'),
                dict(image_id='c', source_image_file_sha256='y'), dict(image_id='d')]
        g = c.exclusion_group_ids(rows, {'b': 'known', 'c': 'known'})
        self.assertEqual(g, dict(a='a', b='a', c='a', d='d'))
        self.assertEqual(c.exclusion_group_ids([dict(image_id='a'),dict(image_id='b')],
                         {'a':None,'b':None}), {'a':'a','b':'b'})

    def test_shuffle_fixed_image_stream_and_same_selected_context(self):
        one = c.build_permutations([('c', 'b', 8), ('c', 'a', 8)])
        two = c.build_permutations([('c', 'a', 8), ('c', 'b', 8)])
        for key in one: np.testing.assert_array_equal(one[key], two[key])
        self.assertNotEqual(c.permutation_sha256(one[('c', 'a')]), c.permutation_sha256(one[('c', 'b')]))
        q = batch([[1, 0]], [[1, 0]])
        donors = [c.DonorImage(i, i, batch([[1, 0], [0, 1]], [[-1, 0], [1, 0]]), np.array([1, 0])) for i in ('a', 'b')]
        plain = c.search_two(q, donors); shuffled = c.search_two(q, donors, mode='shuffled')
        self.assertEqual(plain.C.tolist(), shuffled.C.tolist())
        self.assertEqual(plain.R[0], 2); self.assertEqual(shuffled.R[0], 0)
        self.assertEqual(shuffled.donors[0][0]['col'], 2)
        self.assertEqual(shuffled.donors[0][0]['center_col'], 3)

    def test_joint_q95_equal_images_and_failure_not_drop_image(self):
        self.assertEqual(c.q95(np.arange(1, 21)), 19)
        m = c.MatchResult(np.array([1., 100.]), np.array([50., 2.]), np.array([True, False]), ['valid', 'zero_sector_norm'], [[], []])
        f = c.fit_thresholds({'a': m}, ['a'])
        self.assertEqual((f['t_ctx'], f['t_ctr']), (1, 50))
        m.valid[:] = False
        with self.assertRaises(ValueError): c.fit_thresholds({'a': m})
        m.valid[:] = True; m.C[0] = np.nan
        with self.assertRaises(ValueError): c.fit_thresholds({'a': m})

    def test_witness_ties_all_overlapping_tiles_and_invalid_retain(self):
        a = np.zeros((448, 448), np.float32)
        a[200:245, 200:245] = 2  # 2025 equal top values, all four tile overlaps.
        boxes = np.array([[0, 0, 256, 256], [192, 0, 448, 256], [0, 192, 256, 448], [192, 192, 448, 448]])
        w = c.witness_cells(a, 1, boxes)
        self.assertEqual(w['witness_pixels'], 2025)
        self.assertEqual({x[0] for x in w['cells']}, {0, 1, 2, 3})
        self.assertFalse(w['eligible'])  # overlap hits edge cells, cannot skip them.
        self.assertFalse(c.veto_decision(True, w, {tuple(x): True for x in w['cells']})['V'])

    def test_witness_exact_integer_cell_boundaries_and_strict_threshold(self):
        a = np.zeros((448, 448), np.float32); a[80:125, 80:125] = 2
        boxes = np.tile(np.array([[0, 0, 448, 448]]), (4, 1))
        w = c.witness_cells(a, 1, boxes)
        self.assertTrue(w['eligible'])
        # pixel83 center maps cell5; pixel84 center maps cell6; all tile copies retained.
        self.assertIn([0, 5, 5], w['cells']); self.assertIn([0, 6, 6], w['cells'])
        support = {tuple(x): True for x in w['cells']}
        self.assertTrue(c.veto_decision(True, w, support)['V'])
        support.pop(tuple(w['cells'][0])); self.assertFalse(c.veto_decision(True, w, support)['V'])
        empty = c.witness_cells(a, 2, boxes)
        self.assertEqual(empty['reason'], 'pixel_positive_empty')
        self.assertTrue(c.veto_decision(True, empty, {})['G_new'])
        gap = c.witness_cells(a, 1, np.tile([[300, 300, 448, 448]], (4, 1)))
        self.assertEqual(gap['reason'], 'unmapped_witness')

    def test_coordinate_spaces_preserve_rounding_difference(self):
        from preflight_context_normal import coordinates
        g = dict(rotations=[dict(angle_degrees=0,inverse_2x3=[[1,0,0],[0,1,0]])],
                 boxes_native_half_open=[[0,0,734,667]]*4,
                 boxes_canvas_half_open=[[0,0,256,256]]*4)
        native,canvas=coordinates([[0,2,2]],g)
        self.assertAlmostEqual(native[0][0], 35*734/448-.5, places=12)
        self.assertAlmostEqual(canvas[0][0], 19.5, places=12)
        self.assertNotEqual(native[0][0]*448/1284,canvas[0][0])

    def test_pixel_positives_outside_top_set_remain_witnesses(self):
        a=np.zeros((448,448),np.float32);a[80:125,80:125]=2;a[160,160]=1.5
        boxes=np.tile([[0,0,448,448]],(4,1))
        w=c.witness_cells(a,1,boxes)
        self.assertEqual(w['witness_pixels'],2026)
        self.assertIn([0,11,11],w['cells'])
        self.assertEqual(w['top_cutoff'],2)

    def test_missing_pair_serialization_preserves_invalid_not_nan_json(self):
        import json
        m=c.MatchResult(np.array([np.nan]),np.array([np.nan]),np.array([False]),
                        ['invalid_paired_center'],[[dict(d_ctr=float('nan'))]])
        value=m.to_dict();self.assertEqual(value['C'],[None])
        self.assertIsNone(value['donors'][0][0]['d_ctr'])
        json.dumps(value,allow_nan=False)


if __name__ == '__main__':
    unittest.main()
