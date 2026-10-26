"""Hand-constructed regression cases for the independent ContextNormal auditor."""
import unittest
import copy
import hashlib
import struct
import audit_context_normal as audit
import numpy as np


def unit_grid():
    a = np.zeros((4, 32, 32, 384), dtype=np.float32)
    a[..., 0] = 1
    return a


def tiny_bank(image, group, centers, contexts=None):
    centers = np.asarray(centers, np.float32)
    return dict(image_id=image, group_id=group, cells=[(0, 2, c + 2) for c in range(len(centers))],
                center=centers, context=centers.copy() if contexts is None else np.asarray(contexts, np.float32),
                permutation=np.arange(len(centers) - 1, -1, -1))


class IndependentAuditTests(unittest.TestCase):
    def test_constant_ring_and_coordinate_order(self):
        d = audit.descriptors(unit_grid(), [(0, 2, 2), (3, 29, 29)])
        self.assertEqual(d['cells'], [(0, 2, 2), (3, 29, 29)])
        for start in [0, 384, 768, 1152]:
            self.assertEqual(d['context'][0, start], .5)
        self.assertEqual(float(np.linalg.norm(d['context'][0])), 1.)

    def test_four_distinct_rim_sectors(self):
        a = unit_grid()
        for side, offsets in enumerate(([(8, x) for x in range(8, 12)], [(y, 12) for y in range(8, 12)],
                                        [(12, x) for x in range(9, 13)], [(y, 8) for y in range(9, 13)])):
            for row, col in offsets:
                a[0, row, col] = 0; a[0, row, col, side + 1] = 1
        d = audit.descriptors(a, [(0, 10, 10)])
        self.assertEqual(d['center'][0, 0], 1.)
        self.assertEqual(list(np.flatnonzero(d['context'][0])), [1, 386, 771, 1156])

    def test_invalid_and_nonfinite_fail(self):
        for cell in [(0, 1, 2), (4, 2, 2)]:
            with self.assertRaises(ValueError): audit.descriptors(unit_grid(), [cell])
        a = unit_grid(); a[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError): audit.descriptors(a, [(0, 2, 2)])

    def test_exact_ties_and_group_exclusion(self):
        q = dict(cells=[(0, 2, 2)], center=np.asarray([[1, 0]], np.float32), context=np.asarray([[1, 0]], np.float32))
        banks = [tiny_bank('b', 'g1', [[1, 0], [1, 0]]), tiny_bank('a', 'g1', [[1, 0], [1, 0]]),
                 tiny_bank('c', 'g2', [[1, 0], [1, 0]]), tiny_bank('q', 'query', [[1, 0]])]
        r = audit.match_queries(q, banks, 'ContextNormal', 'query')[0]
        self.assertEqual([x['image_id'] for x in r['donors']], ['a', 'c'])
        self.assertTrue(all(x['col'] == 2 for x in r['donors']))
        self.assertEqual(r['C'], 0.)

    def test_context_does_not_reroute_for_center(self):
        q = dict(cells=[(0, 2, 2)], center=np.asarray([[1, 0]], np.float32), context=np.asarray([[1, 0]], np.float32))
        banks = [tiny_bank(i, i, [[0, 1], [1, 0]], [[1, 0], [0, 1]]) for i in ['a', 'b']]
        r = audit.match_queries(q, banks, 'ContextNormal', 'query')[0]
        self.assertEqual(r['R'], 1.)
        self.assertTrue(all(x['col'] == 2 for x in r['donors']))
        shuffled = audit.match_queries(q, banks, 'ShuffledPair', 'query')[0]
        self.assertEqual(shuffled['R'], 0.)
        self.assertTrue(all(x['center_col'] == 3 for x in shuffled['donors']))

    def test_source_group_transitive_closure(self):
        rec = [dict(image_id='a', source_image_file_sha256='same'), dict(image_id='b', source_image_file_sha256='same'),
               dict(image_id='c', source_image_file_sha256='other'), dict(image_id='z')]
        self.assertEqual(audit.exclusion_ids(rec, {'b': 'known', 'c': 'known'}), {'a': 'a', 'b': 'a', 'c': 'a', 'z': 'z'})

    def test_nested_q95_not_pooled_or_interpolated(self):
        self.assertEqual(audit.sample_quantile(range(50)), 47.)
        rows = [[(float(i), float(50 - i))] * (1 if i % 2 else 5) for i in range(50)]
        self.assertEqual(audit.paired_image_quantiles(rows), (47., 48.))
        rows[0] = [(1., float('nan'))]
        with self.assertRaises(ValueError): audit.paired_image_quantiles(rows)

    def test_mapping_uses_pixel_centers(self):
        native, canvas = audit.token_coordinates(448, 448, (0, 2, 2))
        self.assertEqual(native, [19.5, 19.5]); self.assertEqual(canvas, native)
        native, canvas = audit.token_coordinates(448, 448, (3, 29, 29))
        self.assertEqual(native, [427.5, 427.5]); self.assertEqual(canvas, native)

    def test_nested_label_rejection_and_budget(self):
        with self.assertRaises(ValueError): audit.reject_labels({'arms': [{'label': 0}]})
        audit.reject_labels({'image_id': 'opaque/Anomaly/name', 'role': 'normal_fit'})
        with self.assertRaises(ValueError): audit.Budget(prior_seconds=1800)

    def test_receipt_identity_cannot_use_numeric_tolerance(self):
        q = dict(cells=[(0, 2, 2)], center=np.asarray([[1, 0]], np.float32), context=np.asarray([[1, 0]], np.float32))
        expected = audit.match_queries(q, [tiny_bank(i, i, [[1, 0]]) for i in ('a', 'b')], 'ContextNormal', 'query')[0]
        got = copy.deepcopy(expected); got['ctx_used'] = True
        self.assertEqual(audit.compare_match(got, expected, 'ContextNormal'), 0.)
        got['donors'][0]['center_col'] += 1
        with self.assertRaises(ValueError): audit.compare_match(got, expected, 'ContextNormal')

    def test_shuffle_payload_encoding_and_full_stream(self):
        p = audit.generate_permutations([('c', 'a', 7), ('c', 'b', 7)])
        encoded = struct.pack('<7q', *p['c', 'a'])
        self.assertEqual(audit.permutation_digest(p['c', 'a']), hashlib.sha256(encoded).hexdigest())
        without_first = audit.generate_permutations([('c', 'b', 7)])
        self.assertFalse(np.array_equal(p['c', 'b'], without_first['c', 'b']))

    def test_scope_change_is_rejected_before_payload(self):
        p = dict(version='context-normal-cpu-interface-v1', status='PREPARED_NOT_RUN', query_count=769, query_cells=[])
        with self.assertRaisesRegex(ValueError, 'Query scope'):
            audit.validate_population(p, {}, {}, {})

    def test_canvas_mapping_does_not_fake_native_scaling(self):
        native, canvas = audit.token_coordinates(1000, 749, (3, 11, 20))
        self.assertNotAlmostEqual((native[0]+.5)*448/1000-.5, canvas[0], places=9)

    def test_audit_budget_honors_prior_elapsed(self):
        budget = audit.Budget(prior_seconds=1500, limit=600)
        self.assertEqual(budget.limit, 300.)
        budget.start -= 301
        with self.assertRaisesRegex(ValueError, 'wall budget'):
            budget.check('synthetic_timeout')


if __name__ == '__main__':
    unittest.main()
