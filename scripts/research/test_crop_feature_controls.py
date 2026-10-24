"""Small CPU checks of mathematical controls and fail-closed cache handling."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import shutil
import subprocess
import sys
from unittest.mock import patch

import prepare_crop_feature_controls as control
import numpy as np


def unit_vectors(rng, rows, dim):
    values = rng.normal(size=(rows, dim))
    return (values / np.linalg.norm(values, axis=1, keepdims=True)).astype(np.float32)


class MatcherChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(381)
        self.query = unit_vectors(self.rng, 17, 7)
        self.bank = unit_vectors(self.rng, 29, 7)

    def test_analytic_distances(self):
        q = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
        b = np.array([[1, 0], [0, 1]], np.float32)
        np.testing.assert_array_equal(control.exact_max_cosine(q, b, 1, 1), [0, 0, 1])

    def test_chunk_boundaries_against_independent_float64_oracle(self):
        expected = np.array([max(0, 1 - max(sum(float(x) * float(y) for x, y in zip(q, b))
                            for b in self.bank)) for q in self.query])
        for qchunk, bchunk in ((1, 1), (3, 5), (16, 28), (100, 100)):
            np.testing.assert_allclose(control.exact_max_cosine(self.query, self.bank, qchunk, bchunk),
                                       expected, atol=control.NUMERIC_ATOL, rtol=0)

    def test_permutation_and_duplicate_nulls(self):
        base = control.exact_max_cosine(self.query, self.bank)
        for changed in (self.bank[self.rng.permutation(len(self.bank))], np.tile(self.bank, (4, 1))):
            np.testing.assert_allclose(control.exact_max_cosine(self.query, changed), base,
                                       atol=control.NUMERIC_ATOL, rtol=0)

    def test_nested_distance_monotonicity(self):
        previous = control.exact_max_cosine(self.query, self.bank[:7])
        for count in (13, 29):
            current = control.exact_max_cosine(self.query, self.bank[:count])
            self.assertTrue(np.all(current <= previous + control.NUMERIC_ATOL))
            previous = current

    def test_resampling_interaction_is_not_forced_zero(self):
        # Branch-crossing cannot be inferred by subtracting the two diagonal arms.
        h, l = np.array([[1, 0]], np.float32), np.array([[0, 1]], np.float32)
        hh, hl, lh, ll = [float(control.exact_max_cosine(q, b)[0]) for q, b in ((h, h), (h, l), (l, h), (l, l))]
        self.assertEqual(hh - ll, 0)
        self.assertEqual(hh - hl - lh + ll, -2)

    def test_invalid_embeddings_rejected_without_repair(self):
        for invalid in (np.zeros((2, 7), np.float32), self.query.astype(np.float64),
                        np.full((2, 7), np.nan, np.float32), np.empty((0, 7), np.float32),
                        self.query * 0.5):
            with self.subTest(shape=invalid.shape, dtype=str(invalid.dtype)), self.assertRaises(ValueError):
                control.exact_max_cosine(invalid, self.bank)
        with self.assertRaises(ValueError):
            control.exact_max_cosine(self.query, self.bank, query_chunk=0)
        with self.assertRaises(ValueError):
            control.exact_max_cosine(self.query, unit_vectors(self.rng, 3, 8))


class SubsetChecks(unittest.TestCase):
    def test_stratum_balance_nesting_and_identity(self):
        refs = ["class/a", "class/b"]
        first = control.nested_indices(refs, 2, angles=(0, 45), crops=2, side=3)
        second = control.nested_indices(refs, 5, angles=(0, 45), crops=2, side=3)
        full = control.nested_indices(refs, 9, angles=(0, 45), crops=2, side=3)
        self.assertTrue(set(first) < set(second) < set(full))
        self.assertEqual(set(full), set(range(72)))
        for values, count in ((first, 2), (second, 5), (full, 9)):
            self.assertEqual(len(values), len(set(values)))
            np.testing.assert_array_equal(np.bincount(values // 9), [count] * 8)
        np.testing.assert_array_equal(first.reshape(8, 2), second.reshape(8, 5)[:, :2])
        np.testing.assert_array_equal(first, control.nested_indices(refs, 2, angles=(0, 45), crops=2, side=3))

    def test_token_identity_not_array_position_drives_priority(self):
        ab = control.nested_indices(["a", "b"], 3, angles=(0,), crops=1, side=3).reshape(2, 3) % 9
        ba = control.nested_indices(["b", "a"], 3, angles=(0,), crops=1, side=3).reshape(2, 3) % 9
        np.testing.assert_array_equal(ab[0], ba[1])
        np.testing.assert_array_equal(ab[1], ba[0])

    def test_invalid_subset_rejected(self):
        for refs, n in (([], 2), (["a", "a"], 2), (["a"], 0), (["a"], 1025)):
            with self.assertRaises(ValueError):
                control.nested_indices(refs, n)


class CacheChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.values = np.array([[1, 0], [0, 1]], np.float32)
        np.save(self.root / "features.npy", self.values)
        self.desc = {"path": "features.npy", "sha256": control.sha(self.root / "features.npy")}

    def tearDown(self):
        self.temp.cleanup()

    def test_header_only_never_content_pass(self):
        report, spent = control.check_array(self.root, self.desc, [2, 2])
        self.assertEqual(report["status"], "HEADER_ONLY_CONTENT_UNVERIFIED")
        self.assertEqual(spent, 0)

    def test_budget_exhaustion_stays_unverified(self):
        report, spent = control.check_array(self.root, self.desc, [2, 2], verify_values=True, bytes_left=0)
        self.assertEqual(report["status"], "CONTENT_NOT_CHECKED_BYTE_BUDGET")
        self.assertEqual(spent, 0)

    def test_hash_and_values_pass(self):
        report, spent = control.check_array(self.root, self.desc, [2, 2], verify_values=True, bytes_left=1024)
        self.assertEqual(report["status"], "HASH_AND_VALUES_PASS")
        self.assertEqual(spent, (self.root / "features.npy").stat().st_size)

    def test_wrong_hash_shape_and_object_pickle_rejected(self):
        with self.assertRaises(ValueError):
            control.check_array(self.root, {**self.desc, "sha256": "0" * 64}, [2, 2], verify_values=True, bytes_left=1024)
        with self.assertRaises(ValueError):
            control.check_array(self.root, self.desc, [1, 4])
        np.save(self.root / "object.npy", np.array([{"key": "must not deserialize"}], dtype=object))
        with self.assertRaises(ValueError):
            control.check_array(self.root, {"path": "object.npy", "sha256": control.sha(self.root / "object.npy")}, [1])

    def test_bad_norm_and_nonbinary_keep_rejected(self):
        np.save(self.root / "bad.npy", np.full((2, 2), 0.5, np.float32))
        with self.assertRaises(ValueError):
            control.check_array(self.root, {"path": "bad.npy", "sha256": control.sha(self.root / "bad.npy")}, [2, 2], verify_values=True, bytes_left=1024)
        np.save(self.root / "keep.npy", np.array([[0, 2]], np.uint8))
        with self.assertRaises(ValueError):
            control.check_array(self.root, {"path": "keep.npy", "sha256": control.sha(self.root / "keep.npy")}, [1, 2], keep=True, verify_values=True, bytes_left=1024)

    def test_traversal_and_symlink_escape_rejected(self):
        for name in (str(self.root / "features.npy"), "../escape.npy"):
            with self.assertRaises(ValueError):
                control.safe_file(self.root, name)
        (self.root / "escape.npy").symlink_to(self.root.parent / "other.npy")
        with self.assertRaises(ValueError):
            control.safe_file(self.root, "escape.npy")

    def test_output_never_overwritten(self):
        output = self.root / "receipt.json"
        control.save_new(output, {"frozen": True})
        original = output.read_bytes()
        with self.assertRaises(FileExistsError):
            control.save_new(output, {"frozen": False})
        self.assertEqual(output.read_bytes(), original)

    def test_missing_or_duplicate_identity_not_ready(self):
        expected = {"a": {"class_name": "x", "role": "normal_fit", "condition": "clean", "source_image_file_sha256": "a" * 64}}
        entry = {"image_id": "a", **expected["a"], "native_wh": [448, 448]}
        bundle = {"schema": "crop-feature-bundle-v1", "source_binding_sha256": {}, "weight_sha256": "w", "images": []}
        f = self.root / "bundle.json"
        with patch.object(control, "source_contract", return_value=({}, {}, expected, "w")):
            f.write_text(json.dumps(bundle))
            result = control.preflight(f)
            self.assertEqual(result["status"], "NOT_READY")
            self.assertEqual(result["missing_images"], ["a"])
            bundle["images"] = [entry]
            f.write_text(json.dumps(bundle))
            self.assertEqual(len(control.preflight(f)["failures"]), 3)  # missing H/L/keep
            bundle["images"] = [entry, entry]
            f.write_text(json.dumps(bundle))
            with self.assertRaises(ValueError):
                control.preflight(f)
            bundle["images"] = [{**entry, "condition": "shift_12_m8"}]
            f.write_text(json.dumps(bundle))
            with self.assertRaises(ValueError):
                control.preflight(f)


class SourceBindingChecks(unittest.TestCase):
    def test_real_frozen_source_contract(self):
        _, groups, expected, _ = control.source_contract()
        self.assertEqual(len(groups), 6)
        self.assertEqual(len(expected), 671)

    def test_empty_bundle_cli_returns_nonzero_and_not_ready_receipt(self):
        binding, _, _, weight = control.source_contract()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle.json"
            output = root / "check.json"
            bundle.write_text(json.dumps({"schema": "crop-feature-bundle-v1", "source_binding_sha256": binding,
                                          "weight_sha256": weight, "images": []}))
            result = subprocess.run([sys.executable, control.__file__, "preflight", "--bundle", str(bundle),
                                     "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            receipt = json.loads(output.read_text())
            self.assertEqual(receipt["status"], "NOT_READY")
            self.assertFalse(receipt["real_experiment_ready"])
            self.assertEqual(len(receipt["missing_images"]), 671)

    def test_modified_cohort_inventory_and_protocol_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "resources").mkdir()
            names = ("run.py", "pilot_core.py", "geometry.py", "protocol.json", "resources/manifest.json", "resources/source_inventory.json")
            for name in names:
                shutil.copyfile(control.SOURCE / name, root / name)
            for name in ("resources/manifest.json", "resources/source_inventory.json", "protocol.json"):
                original = (root / name).read_bytes()
                with (root / name).open("ab") as stream:
                    stream.write(b" ")
                with patch.object(control, "SOURCE", root), self.assertRaises(ValueError):
                    control.source_contract()
                (root / name).write_bytes(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt and args.receipt.exists():
        raise FileExistsError(args.receipt)
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.receipt:
        control.save_new(args.receipt, {"status": "PASS" if result.wasSuccessful() else "FAIL",
                         "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                         "scope": "Small synthetic vectors and temporary synthetic files only; no real embeddings, images, labels, model or GPU.",
                         "numpy_version": np.__version__, "score_abs_tolerance": control.NUMERIC_ATOL,
                         "preparation_script_sha256": control.sha(control.__file__), "test_script_sha256": control.sha(__file__)})
    raise SystemExit(0 if result.wasSuccessful() else 1)
