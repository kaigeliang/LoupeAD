"""Independent expanded-pixel oracles; no dataset/cache files are read."""

import unittest

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.research.validate_region_readout import exact_pixel_metrics


def expanded_rank_oracle(scores, positives):
    """Each supplied score represents exactly 196 binary-labelled pixels."""
    scores = np.asarray(scores).ravel()
    positives = np.asarray(positives).ravel()
    labels = np.concatenate([
        np.r_[np.ones(int(n), dtype=bool), np.zeros(196 - int(n), dtype=bool)]
        for n in positives
    ])
    expanded = np.repeat(scores, 196)
    return roc_auc_score(labels, expanded), average_precision_score(labels, expanded)


def expanded_pro_oracle(expanded_scores, component_labels, limit=.05):
    """Threshold actual pixels and integrate the resulting PRO polyline."""
    background = component_labels == 0
    regions = [component_labels == value for value in np.unique(component_labels) if value]
    curve = [(0., 0.)]
    for threshold in np.unique(expanded_scores)[::-1]:
        selected = expanded_scores >= threshold
        fpr = selected[background].mean()
        pro = np.mean([selected[region].mean() for region in regions])
        curve.append((float(fpr), float(pro)))
    clipped = [curve[0]]
    for point in curve[1:]:
        if point[0] <= limit:
            clipped.append(point)
        else:
            previous = clipped[-1]
            fraction = (limit - previous[0]) / (point[0] - previous[0])
            clipped.append((limit, previous[1] + fraction * (point[1] - previous[1])))
            break
    x, y = np.array(clipped).T
    return float(np.trapezoid(y, x) / limit)


class ExactPixelMetricsTests(unittest.TestCase):
    def test_weighted_rank_metrics_match_sklearn_with_mixed_label_ties(self):
        rng = np.random.default_rng(119)
        for _ in range(24):
            # Many equal scores, each with both positive and negative pixels.
            scores = rng.integers(-2, 3, size=16).astype(float)
            positives = rng.integers(1, 196, size=16)
            mass = positives / positives.sum()
            actual = exact_pixel_metrics(scores, positives, mass, 1)
            auroc, ap = expanded_rank_oracle(scores, positives)
            self.assertAlmostEqual(actual['pixel_auroc'], auroc, places=13)
            self.assertAlmostEqual(actual['pixel_ap'], ap, places=13)
            order = rng.permutation(len(scores))
            reordered = exact_pixel_metrics(scores[order], positives[order], mass[order], 1)
            for metric in actual:
                self.assertAlmostEqual(actual[metric], reordered[metric], places=13)

    def test_all_equal_scores_have_prevalence_ap_and_chance_auc(self):
        positives = np.array([0, 196, 3, 100])
        actual = exact_pixel_metrics(np.zeros(4), positives, positives / positives.sum(), 1)
        self.assertAlmostEqual(actual['pixel_auroc'], .5)
        self.assertAlmostEqual(actual['pixel_ap'], positives.sum() / (4 * 196))
        self.assertAlmostEqual(actual['aupro_005'], .025)

    def test_single_region_pro_hand_calculations(self):
        cases = [
            # Perfect ranks include a vertical PRO jump at FPR=0.
            ([2., 1.], [196, 0], [1., 0.], 1.),
            ([1., 2.], [196, 0], [1., 0.], 0.),
            ([1., 1.], [196, 0], [1., 0.], .025),
            # First operating point is (FPR=1/3, PRO=1); clip at .05.
            ([2., 1.], [98, 0], [1., 0.], .075),
        ]
        for scores, positives, mass, expected in cases:
            with self.subTest(scores=scores, positives=positives):
                actual = exact_pixel_metrics(scores, positives, mass, 1)
                self.assertAlmostEqual(actual['aupro_005'], expected, places=13)

    def test_pro_preserves_vertical_jump_inside_integration_interval(self):
        # Curve: (0,0)->(0,.5)->(.02,.5)->(.02,1)->(1,1).
        # Area to .05 is .02*.5 + .03*1 = .04; normalized PRO is .8.
        scores = np.r_[4., 3., 2., np.ones(49)]
        positives = np.r_[196, 0, 196, np.zeros(49, dtype=int)]
        mass = np.r_[1., 0., 1., np.zeros(49)]
        actual = exact_pixel_metrics(scores, positives, mass, 2)
        self.assertAlmostEqual(actual['aupro_005'], .8, places=13)

    def test_exact_448_projection_matches_explicit_pixel_and_region_oracles(self):
        rng = np.random.default_rng(927)
        scores = rng.integers(-3, 4, size=(32, 32)).astype(float)
        gt = np.zeros((448, 448), dtype=bool)
        # Disconnected components, differing sizes, including patch boundaries.
        gt[3:16, 7:20] = True
        gt[110:150, 205:227] = True
        gt[431:448, 426:448] = True
        components, count = label(gt, np.ones((3, 3)))
        areas = np.bincount(components.ravel())
        component_mass = np.zeros(gt.shape)
        component_mass[gt] = 1 / areas[components[gt]]
        positives = gt.reshape(32, 14, 32, 14).sum((1, 3))
        mass = component_mass.reshape(32, 14, 32, 14).sum((1, 3))
        actual = exact_pixel_metrics(scores, positives, mass, count)
        expanded = np.repeat(np.repeat(scores, 14, axis=0), 14, axis=1)
        self.assertAlmostEqual(actual['pixel_auroc'], roc_auc_score(gt.ravel(), expanded.ravel()), places=13)
        self.assertAlmostEqual(actual['pixel_ap'], average_precision_score(gt.ravel(), expanded.ravel()), places=13)
        self.assertAlmostEqual(actual['aupro_005'], expanded_pro_oracle(expanded, components), places=13)


if __name__ == '__main__':
    unittest.main()
