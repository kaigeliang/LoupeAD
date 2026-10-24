"""Synthetic-only tests; do not evaluate the candidate on frozen observations."""
import importlib.util
import pathlib
import tempfile
import unittest

PATH = pathlib.Path(__file__).with_name('analyze_pixel_supported_gate.py')
spec = importlib.util.spec_from_file_location('pixel_gate_under_test', PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def component(area, hits, cid=1):
    return dict(component_id=cid, area=area, small=area <= 196, hits={'HF': hits})


class PixelSupportedGateTests(unittest.TestCase):
    def test_pixel_and_image_ties_are_strict(self):
        theta = m.frozen_threshold([0.] * 48 + [2., 2.])
        self.assertEqual(theta, 2.)
        self.assertFalse(2. > theta)
        self.assertFalse(m.pixel_supported(True, 2., theta))
        self.assertTrue(m.pixel_supported(True, 2.00001, theta))
        with self.assertRaises(ValueError):
            m.pixel_supported(True, float('nan'), theta)

    def test_empty_alarm_suppression_and_no_alarm_recovery(self):
        self.assertFalse(m.pixel_supported(True, 1., 2.))
        self.assertFalse(m.pixel_supported(False, 3., 2.))
        self.assertFalse(m.pixel_supported(False, 1., 2.))
        self.assertTrue(m.pixel_supported(True, 3., 2.))

    def test_mutually_exclusive_strata(self):
        cases = [(True, 2, 3, 'small_gt_hit'), (True, 0, 3, 'large_gt_hit_only'),
                 (True, 0, 0, 'pixel_positive_no_gt_hit'), (False, 0, 0, 'pixel_empty')]
        for positive, small, large, expected in cases:
            self.assertEqual(m.failure_stratum(positive, small, large), expected)
        with self.assertRaises(ValueError):
            m.failure_stratum(False, 1, 0)

    def test_gt_external_hotspot_is_retained_without_gt_input(self):
        self.assertTrue(m.pixel_supported(True, 4., 2.))
        self.assertEqual(m.failure_stratum(True, 0, 0), 'pixel_positive_no_gt_hit')
        mixed = [component(20, 0), component(300, 17, 2)]
        stats = m.component_stats(mixed)
        self.assertFalse(stats['only_small'])
        self.assertEqual(stats['small_hits'], 0)
        self.assertEqual(stats['large_hits'], 1)
        self.assertTrue(m.pixel_supported(True, 4., 2.))

    def test_pointwise_mask_invariance_including_ties(self):
        maps = [[0., 1., 2.], [0., 2., 2.01], [3., 3., 0.]]
        for values in maps:
            for alarm in (False, True):
                gate = m.pixel_supported(alarm, max(values), 2.)
                old = [alarm and v > 2. for v in values]
                new = [gate and v > 2. for v in values]
                self.assertEqual(new, old)

    def test_hits_and_coverage_preserved_but_image_recall_can_drop(self):
        rows = [dict(label=1, components=[component(20, 7), component(300, 19, 2)]),
                dict(label=1, components=[component(10, 0)]),
                dict(label=0, components=[])]
        before = m.binary_metrics(rows, [True, True, True])
        after = m.binary_metrics(rows, [True, False, False])
        for metric in ('gated_small_hits', 'gated_small_coverage_sum',
                       'gated_all_hits', 'gated_all_coverage_sum'):
            self.assertEqual(before[metric], after[metric])
        self.assertLess(after['recall'], before['recall'])
        self.assertEqual(before['only_small_images'], 1)
        self.assertEqual(after['only_small_recall'], 0.)
        self.assertNotIn('auroc', after)
        self.assertNotIn('ap', after)

    def test_old_ranking_ties(self):
        self.assertEqual(m.rank_metrics([0, 1], [2., 2.]), (.5, .5))
        self.assertEqual(m.rank_metrics([0, 1, 1], [0., 1., 2.]), (1., 1.))

    def test_bootstrap_shared_original_image_weights(self):
        rows = {}
        for cls in ('a', 'b'):
            for label in (0, 1):
                for image in range(2):
                    for seed in (17, 29):
                        for condition in ('clean', 'shift'):
                            ident = f'{cls}/{label}/{image}'
                            rows[cls, seed, condition, ident] = dict(
                                class_name=cls, label=label, image=ident, condition=condition,
                                baseline=True, candidate=(image == 1), stats={'has_small': bool(label)})
        protocol = {'bootstrap': {'draws': 2000, 'seed': 20261023},
                    'scope': {'classes': ['a', 'b'], 'conditions': ['clean', 'shift']}}
        first = m.bootstrap_intervals(rows, protocol)
        self.assertEqual(first, m.bootstrap_intervals(rows, protocol))
        indexed = {(r['scope'], r['metric']): r for r in first}
        for metric in ('macro_fpr_delta', 'macro_recall_delta', 'pooled_small_image_recall_delta'):
            for endpoint in ('lower', 'upper'):
                self.assertEqual(indexed['clean', metric][endpoint], indexed['shift', metric][endpoint])
                self.assertEqual(indexed['clean', metric][endpoint], indexed['all4', metric][endpoint])
        self.assertTrue(all(r['upper'] <= 0 for r in first))

    def test_csv_empty_with_frozen_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'empty.csv'
            m.write_csv(path, [], ['image', 'transition'])
            self.assertEqual(path.read_text(), 'image,transition\n')
            self.assertEqual(m.read_csv(path), [])


if __name__ == '__main__':
    unittest.main()
