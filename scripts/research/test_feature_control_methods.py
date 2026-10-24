"""Small independent CPU oracles; no files, model, real data, or GPU execution.

Run: python scripts/research/test_feature_control_methods.py
Torch/CUDA execution is deliberately not part of this synthetic CPU gate.
"""
import json
import math
import sys
import unittest

import numpy as np

from feature_control_methods import (
    DensityCache, FeatureSearch, Neighbors, ldknn_scores,
    patchcore_image_score, stable_patchcore_weight,
)


ERRORS = {"fp64_cosine_max_abs": 0., "fp64_unit_sphere_l2_max_abs": 0.}


def unit_rows(seed, n, d):
    a = np.random.default_rng(seed).standard_normal((n, d))
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def oracle(query, parent, subset, k, token_ids=None, exclude=None, metric="cosine"):
    """Scalar math.fsum FP64 dot, Python tuple ordering; no kernel helper calls."""
    result_d, result_i = [], []
    for qi, q in enumerate(query):
        candidates = []
        for j in subset:
            if exclude is not None and token_ids[j] == exclude[qi]:
                continue
            dot = math.fsum(float(a) * float(b) for a, b in zip(q, parent[j]))
            d = max(0., 1. - dot)
            if metric == "unit_sphere_euclidean":
                d = math.sqrt(2. * d)
            candidates.append((d, int(j)))
        chosen = sorted(candidates)[:k]
        result_d.append([x[0] for x in chosen])
        result_i.append([x[1] for x in chosen])
    return np.array(result_d), np.array(result_i, np.int64)


class NumericalControls(unittest.TestCase):
    def test_fp64_oracle_and_chunk_boundaries(self):
        q, bank = unit_rows(1, 11, 17), unit_rows(2, 23, 17)
        for qc, bc in [(1, 1), (3, 4), (7, 8), (20, 40)]:
            search = FeatureSearch(qc, bc, qc * bc * 4)
            bound = search.bind(bank)
            for k in (1, 3, 9, 23):
                actual = search.knn(q, bound, k)
                expected, ids = oracle(q, bank, range(len(bank)), k)
                np.testing.assert_array_equal(actual.indices, ids)
                error = float(np.abs(actual.distances - expected).max())
                ERRORS["fp64_cosine_max_abs"] = max(ERRORS["fp64_cosine_max_abs"], error)
                self.assertLessEqual(error, 3e-7)
                l2 = actual.to_metric("unit_sphere_euclidean")
                expected_l2 = np.sqrt(2 * expected)
                error_l2 = float(np.abs(l2.distances - expected_l2).max())
                ERRORS["fp64_unit_sphere_l2_max_abs"] = max(ERRORS["fp64_unit_sphere_l2_max_abs"], error_l2)
                self.assertLessEqual(error_l2, 4e-7)
            self.assertLessEqual(search.stats["peak_similarity_bytes"], qc * bc * 4)

    def test_duplicate_ties_and_noncontiguous_parent_indices(self):
        parent = np.array([[1, 0]] * 5 + [[0, 1]] * 4 + [[-1, 0]], np.float32)
        q = np.array([[1, 0], [0, 1], [0, -1]], np.float32)
        subset = np.array([9, 8, 6, 4, 3, 1])
        for bc in (1, 2, 3, 9):
            search = FeatureSearch(2, bc)
            bank = search.bind(parent)
            for k in (1, 2, 5, 6):
                actual = search.knn(q, bank, k, bank_indices=subset)
                d, ids = oracle(q, parent, subset, k)
                np.testing.assert_array_equal(actual.indices, ids)
                np.testing.assert_array_equal(actual.distances, d)

    def test_nested_incremental_search_matches_separate(self):
        parent, q = unit_rows(3, 19, 8), unit_rows(4, 7, 8)
        subsets = [np.array([8, 1, 11]), np.array([15, 11, 1, 8, 3, 17]), np.arange(19)[::-1]]
        search = FeatureSearch(3, 4)
        bank = search.bind(parent)
        actual = search.nested_knn(q, bank, subsets, k=3)
        self.assertEqual(search.stats["dot_products"], 7 * 19)
        for scope, output in zip(subsets, actual):
            expected, ids = oracle(q, parent, scope, 3)
            np.testing.assert_array_equal(output.indices, ids)
            np.testing.assert_allclose(output.distances, expected, atol=2e-7, rtol=0)
        for previous, current in zip(actual, actual[1:]):
            self.assertTrue((current.distances[:, 0] <= previous.distances[:, 0] + 2e-7).all())

    def test_self_exclusion_uses_identity_not_zero_distance(self):
        parent = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], np.float32)
        search = FeatureSearch(2, 1)
        token_ids = np.array([400, 900, 100, 700])
        bank = search.bind(parent, token_ids)
        actual = search.knn(parent[:2], bank, k=3, exclude_token_ids=token_ids[:2])
        np.testing.assert_array_equal(actual.indices, [[1, 2, 3], [0, 2, 3]])
        np.testing.assert_array_equal(actual.distances[:, 0], [0, 0])
        # Missing IDs remove no candidate; repeated query IDs are legitimate.
        actual = search.knn(parent[:2], bank, exclude_token_ids=np.array([999, 999]))
        np.testing.assert_array_equal(actual.indices, [[0], [0]])

    def test_density_lazy_subset_and_full_cache(self):
        parent = np.array([[1, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], np.float32)
        search = FeatureSearch(2, 2)
        bank = search.bind(parent, np.array([8, 2, 5, 9, 4]))
        full = DensityCache(search, bank, k=2)
        selected = DensityCache(search, bank, k=2, bank_indices=np.array([0, 2, 3]))
        ids = np.array([[3, 0, 3], [0, 0, 3]])
        full_d = full.get(ids)
        self.assertEqual(full.count, 2)
        self.assertEqual(full.stats["search_query_rows"], 2)
        calls = full.search_calls
        np.testing.assert_array_equal(full.get(ids), full_d)
        self.assertEqual(full.search_calls, calls)
        for cache in (full, selected):
            got = cache.get(np.array([0, 3]))
            expected, _ = oracle(parent[[0, 3]], parent, cache.scope, 2,
                                 bank.token_ids, bank.token_ids[[0, 3]], "unit_sphere_euclidean")
            np.testing.assert_allclose(got, expected.mean(axis=1), atol=4e-8, rtol=0)
        self.assertNotEqual(float(full.get(np.array([0]))[0]), float(selected.get(np.array([0]))[0]))
        self.assertAlmostEqual(float(full.get(np.array([0]))[0]), math.sqrt(2) / 2, places=7)
        # mean(sqrt(d2)) != sqrt(mean(d2)); the duplicate zero must remain.
        self.assertNotAlmostEqual(float(full.get(np.array([0]))[0]), 1., places=4)
        with self.assertRaises(ValueError):
            selected.get(np.array([1]))
        full.precompute()
        self.assertEqual(full.count, 5)
        self.assertEqual(full.stats["scope_size"], 5)

    def test_ldknn_signed_alpha_zero_and_full_scope_null(self):
        search = FeatureSearch(2, 2)
        parent = np.eye(4, dtype=np.float32)
        bank = search.bind(parent)
        nn = search.knn(parent[:2], bank).to_metric("euclidean")
        cache = DensityCache(search, bank, 2)
        density = cache.get(nn.indices)
        scores = ldknn_scores(nn, density, alpha=1)
        self.assertTrue((scores < 0).all())
        np.testing.assert_array_equal(ldknn_scores(nn, density, alpha=0), nn.distances[:, 0])
        np.testing.assert_array_equal(ldknn_scores(nn, cache.get(nn.indices), 1), scores)

    def test_stable_softmax_extremes_and_single_neighbor(self):
        self.assertEqual(stable_patchcore_weight(5., [5.]), 0.)
        self.assertAlmostEqual(stable_patchcore_weight(0., [0., 0., 0.]), 2 / 3, places=15)
        self.assertAlmostEqual(stable_patchcore_weight(10000., [10000., 10001.]),
                               1 - 1 / (1 + math.e), places=15)
        self.assertAlmostEqual(stable_patchcore_weight(1e300, [1e300, 1e300]), .5, places=15)
        self.assertEqual(stable_patchcore_weight(0., [0., 10000.]), 1.)
        with self.assertRaises(ValueError):
            stable_patchcore_weight(1., [2., 3.])

    def test_patchcore_independent_formula_validity_tie_and_reuse(self):
        parent = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], np.float32)
        query = np.array([[.6, .8], [.6, -.8], [-1, 0]], np.float32)
        search = FeatureSearch(2, 2)
        bank = search.bind(parent)
        nn = search.knn(query, bank).to_metric("euclidean")
        before = search.stats["dot_products"]
        got = patchcore_image_score(query, bank, search, b=3, nearest=nn,
                                    valid=np.array([True, True, False]), query_ids=np.array([50, 10, 20]))
        self.assertEqual(got["query_index"], 1)
        self.assertEqual(got["query_id"], 10)
        self.assertEqual(got["matched_index"], 3)
        self.assertEqual(set(got["neighbor_indices"]), {0, 2, 3})
        d0 = float(nn.distances[1, 0])
        ds = [math.sqrt(2 * (1 - math.fsum(float(x) * float(y) for x, y in zip(query[1], parent[j]))))
              for j in [0, 2, 3]]
        expected = d0 * (1 - math.exp(d0) / sum(math.exp(d) for d in ds))
        self.assertAlmostEqual(got["score"], expected, places=7)
        # Only m*→bank and q*→3 neighbors were added, not 3 queries→bank.
        self.assertEqual(search.stats["dot_products"] - before, 4 + 3)

    def test_patchcore_force_self_even_when_duplicate_tie_excludes_it(self):
        parent = np.array([[1, 0]] * 6 + [[0, 1]], np.float32)
        query = np.array([[0, 1]], np.float32)
        search = FeatureSearch(2, 2)
        bank = search.bind(parent)
        # Simulate a valid selected-subset match to row5 among identical rows.
        scope = np.array([5, 6])
        q = np.array([[1, 0]], np.float32)
        nn = search.knn(q, bank, bank_indices=scope).to_metric("euclidean")
        got = patchcore_image_score(q, bank, search, b=3, nearest=nn)
        self.assertEqual(got["matched_index"], 5)
        self.assertEqual(set(got["neighbor_indices"]), {0, 1, 5})
        self.assertEqual(got["score"], 0.)
        got = patchcore_image_score(query, bank, search, b=1)
        self.assertEqual(got["weight"], 0.)

    def test_small_sqrt_error_is_not_raw_float_vector_l2_claim(self):
        parent = unit_rows(23, 12, 29)
        search = FeatureSearch(4, 5)
        bank = search.bind(parent)
        nn = search.knn(parent, bank).to_metric("euclidean")
        d, ix = oracle(parent, parent, range(12), 1, metric="unit_sphere_euclidean")
        np.testing.assert_array_equal(nn.indices, ix)
        error = float(np.abs(nn.distances - d).max())
        ERRORS["near_zero_sqrt_oracle_max_abs"] = error
        self.assertLessEqual(error, 8e-4)
        # Near zero, a small FP32 dot error is magnified by sqrt. Do not use
        # the random non-self tolerance to certify raw vector Euclidean L2.

    def test_reject_bad_inputs_and_budget(self):
        with self.assertRaises(ValueError):
            FeatureSearch(4, 4, 63)
        search = FeatureSearch(2, 2)
        parent = np.eye(3, dtype=np.float32)
        bank = search.bind(parent)
        bads = [parent.astype(np.float64), parent * 2, parent[:0], np.full_like(parent, np.nan)]
        for bad in bads:
            with self.assertRaises(ValueError):
                search.bind(bad)
        with self.assertRaises(ValueError):
            search.bind(parent, np.array([1, 1, 2]))
        for scopes in ([[0, 0]], [[4]], [[]]):
            with self.assertRaises(ValueError):
                search.nested_knn(parent, bank, scopes)
        with self.assertRaises(ValueError):
            search.nested_knn(parent, bank, [np.array([0, 1]), np.array([1, 2])])
        with self.assertRaises(ValueError):
            search.knn(parent, bank, 3, exclude_token_ids=np.arange(3))
        with self.assertRaises(ValueError):
            DensityCache(search, bank, k=3)
        with self.assertRaises(ValueError):
            patchcore_image_score(parent, bank, search, b=2, valid=np.zeros(3, bool))
        with self.assertRaises(ValueError):
            search.knn(parent, bank, k=True)
        with self.assertRaises(ValueError):
            Neighbors(np.zeros((1, 1), np.float32), np.zeros((1, 1), np.int64), "euclidean").to_metric("cosine")

    def test_existing_matcher_cpu_adapter_and_no_torch_import(self):
        class Guard:
            count = 0
            def check(self):
                self.count += 1
        class Matcher:
            qc, bc, torch, guard = 2, 3, None, Guard()
        matcher = Matcher()
        search = FeatureSearch.from_matcher(matcher)
        bank = search.bind(np.eye(3, dtype=np.float32))
        search.knn(np.eye(3, dtype=np.float32), bank)
        self.assertGreater(matcher.guard.count, 0)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NumericalControls)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({"status": "CPU_SYNTHETIC_PASS" if result.wasSuccessful() else "FAIL",
                      "tests": result.testsRun, "oracle_errors": ERRORS,
                      "cuda_validation": "NOT_RUN", "real_features": "NOT_READ"}, sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
