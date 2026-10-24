"""CPU tests for boundaries, identity, row selection, layout and failure receipts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

import export_crop_features as export


def execution():
    return {"schema": export.SCHEMA, "exporter_sha256": export.sha(export.__file__),
            "authorization": {"gpu_export": True, "scope": "600_clean_normals_71_references"},
            "plan": {"path": "plan.json", "sha256": "a" * 64},
            "source_pins": {}, "parity": {"atol": 2e-5, "rtol": 0},
            "resources": {"gpu_uuid": "GPU-test", "batch_size": 4, "max_memory_fraction": .15,
                          "max_allocated_bytes": 6 * 1024**3, "allow_shared_gpu": True,
                          "stage_timeout_seconds": {"preflight": 30, "parity": 30, "export": 30},
                          "min_free_disk_bytes": 0}}


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_import_does_not_load_torch(self):
        script = "import sys; import export_crop_features; assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, "-B", "-c", script], cwd=Path(export.__file__).parent, check=True)

    def test_execution_rejects_changed_scope_or_code(self):
        value = execution()
        export.validate_execution(value, "preflight")
        value["authorization"]["scope"] = "test"
        with self.assertRaisesRegex(ValueError, "authorization"):
            export.validate_execution(value, "preflight")
        value = execution()
        value["exporter_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "code pin"):
            export.validate_execution(value, "preflight")

    def test_execution_rejects_unbounded_resources(self):
        for key, bad in (("batch_size", 9), ("max_memory_fraction", .9), ("max_allocated_bytes", 0),
                         ("gpu_uuid", "0"), ("allow_shared_gpu", "yes")):
            value = execution()
            value["resources"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                export.validate_execution(value, "preflight")
        value = execution()
        value["resources"]["stage_timeout_seconds"]["preflight"] = 0
        with self.assertRaises(ValueError):
            export.validate_execution(value, "preflight")

    def test_frozen_parity_tolerance_is_not_relaxed(self):
        value = execution()
        value["parity"]["atol"] = .01
        with self.assertRaisesRegex(ValueError, "tolerance"):
            export.validate_execution(value, "parity")

    def test_historical_hash_mismatch_is_disclosed_not_relabelled(self):
        entries = [{"image_id": "normal_ref", "role": "reference", "H": {"payload_sha256": "a" * 64},
                    "L": {"payload_sha256": "b" * 64}}]
        declarations = {"normal_ref": {"H": "a" * 64, "L": "c" * 64, "source_receipt_sha256": "d" * 64}}
        result = export.historical_comparison(entries, declarations)
        self.assertEqual([x["status"] for x in result["rows"]], ["HASH_EQUAL", "HASH_DIFFERENT"])
        self.assertEqual(result["origin_kind"], "separately_authorized_new_encoding")
        self.assertEqual([x["status"] for x in export.historical_comparison(entries, {})["rows"]], ["UNAVAILABLE"] * 2)
        with self.assertRaises(ValueError):
            export.historical_comparison(entries, {"test": declarations["normal_ref"]})

    def test_npz_reads_only_named_normal_row(self):
        path = self.root / "baseline.npz"
        keep = np.zeros((103, 32, 32), np.uint8)
        keep[2, 5, 7] = 1
        keep[100:] = 255  # Forbidden later rows must not be validated/returned.
        np.savez_compressed(path, keep=keep, images=np.array(["normal" + str(i) for i in range(103)]),
                            unrelated_object=np.array([{"must_not_unpickle": True}], dtype=object))
        got = export.npz_row(path, "keep", 2, keep.shape, "bu")
        self.assertEqual(got.shape, (32, 32))
        self.assertEqual(int(got.sum()), 1)
        self.assertEqual(export.npz_row(path, "images", 2, (103,), "US").item(), "normal2")
        with self.assertRaises(ValueError):
            export.npz_row(path, "unrelated_object", 0, (1,), "O")
        with self.assertRaises(ValueError):
            export.npz_row(path, "keep", 2, (102, 32, 32), "bu")

    def test_source_symlink_requires_explicit_root(self):
        inside, outside = self.root / "inside", self.root / "outside"
        inside.mkdir()
        outside.mkdir()
        (outside / "source").write_text("pin me")
        (inside / "linked").symlink_to(outside / "source")
        with self.assertRaisesRegex(ValueError, "escapes"):
            export.source_file(inside, "linked", [inside])
        self.assertEqual(export.source_file(inside, "linked", [inside, outside]), (outside / "source").resolve())
        for path in ("../outside/source", str(outside / "source")):
            with self.assertRaises(ValueError):
                export.source_file(inside, path, [inside, outside])

    def test_array_hash_payload_and_no_overwrite(self):
        values = np.zeros((1, 384), np.float32)
        values[:, 0] = 1
        desc = export.save_array(self.root, "array.npy", values, values.shape)
        self.assertEqual(desc["sha256"], export.sha(self.root / "array.npy"))
        self.assertEqual(desc["payload_sha256"], hashlib.sha256(values.tobytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            export.save_array(self.root, "array.npy", values, values.shape)
        self.assertTrue(np.array_equal(np.load(self.root / "array.npy", allow_pickle=False), values))

    def test_invalid_features_and_keep_are_rejected(self):
        valid = np.zeros((1, 384), np.float32)
        valid[0, 0] = 1
        for arr in (np.zeros_like(valid), valid.astype(np.float64), np.full_like(valid, np.nan), valid * 2):
            with self.assertRaises(ValueError):
                export.validate_features(arr, (1, 384))
        with self.assertRaises(ValueError):
            export.save_array(self.root, "bad.npy", np.array([[2]], np.uint8), (1, 1), keep=True)

    def test_execution_lock_excludes_concurrent_stage(self):
        with export.task_lock("synthetic", self.root):
            with self.assertRaisesRegex(ValueError, "holds"):
                with export.task_lock("synthetic", self.root):
                    self.fail("lock incorrectly acquired")
        with export.task_lock("synthetic", self.root):
            pass

    def test_stage_timeout(self):
        with self.assertRaises(TimeoutError):
            with export.time_limit(.02):
                time.sleep(.1)

    def test_prior_receipt_is_bound_to_current_inputs(self):
        path = self.root / "receipt.json"
        record = {"status": "PARITY_PASS", "execution_sha256": "e", "input_seal_sha256": "s",
                  "exporter_sha256": export.sha(export.__file__)}
        path.write_text(json.dumps(record))
        export.require_receipt(path, "PARITY_PASS", {"input_seal_sha256": "s"}, "e")
        for status, seal, exec_hash in (("EXPORT_COMPLETE", "s", "e"), ("PARITY_PASS", "other", "e"), ("PARITY_PASS", "s", "other")):
            with self.assertRaises(ValueError):
                export.require_receipt(path, status, {"input_seal_sha256": seal}, exec_hash)

    def test_failure_receipt_and_existing_output_refusal(self):
        src = self.root / "source"
        src.mkdir()
        config = self.root / "execution.json"
        config.write_text(json.dumps(execution()))
        out = self.root / "stage"
        args = ["preflight", "--execution", str(config), "--source-root", str(src), "--output", str(out)]
        with mock.patch.object(export, "verify_inputs", side_effect=ValueError("synthetic input hash failure")):
            self.assertEqual(export.main(args), 1)
        failure = json.loads((out / "failure.json").read_text())
        self.assertEqual(failure["status"], "FAILED")
        self.assertFalse(failure["automatic_retry"])
        self.assertFalse((out / "receipt.json").exists())
        with self.assertRaises(FileExistsError):
            export.main(args)
        with self.assertRaisesRegex(ValueError, "RESUME_NOT_SUPPORTED"):
            export.main(args + ["--resume"])

    def test_frozen_normal_scope_matches_existing_plan(self):
        root = Path(export.__file__).resolve().parents[2]
        source = root / "research/outputs/p3_crop_boundary_v1/evidence/crop6_v1"
        manifest = json.loads((source / "resources/manifest.json").read_text())
        protocol = json.loads((source / "protocol.json").read_text())
        plan = json.loads((root / "research/outputs/cvpr_feasibility_v1/feature_control_protocol.json").read_text())
        expected, groups = export.source_expected(manifest, protocol)
        self.assertEqual(expected, plan["expected_images"])
        self.assertEqual(groups, plan["groups"])
        self.assertEqual(sum(64 if x["role"] == "reference" else 8 for x in expected.values()), 9344)
        manifest["classes"]["candle"]["test"].append(manifest["classes"]["candle"]["normal_fit"][0])
        with self.assertRaisesRegex(ValueError, "test identity"):
            export.source_expected(manifest, protocol)

    def test_reference_rotation_and_crop_order(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed in this CPU interpreter")
        high = [np.zeros((448, 448, 3), np.uint8) for _ in range(4)]
        low = [np.zeros_like(x) for x in high]
        for i in range(4):
            high[i][30, 20, 0] = i + 1
            low[i][30, 20, 1] = i + 11
        geo = types.SimpleNamespace(load_views=lambda *a: (high[0], high, low, (800, 600)),
                                    boxes=lambda *a: [(0, 0, 457, 343)] * 4,
                                    canvas_boxes=lambda *a: [(0, 0, 256, 256)] * 4)
        _, ref, coords = export.branch_views(geo, self.root, "normal", True)
        self.assertEqual(len(ref["H"]), 32)
        self.assertEqual([int(x[30, 20, 0]) for x in ref["H"][:4]], [1, 2, 3, 4])
        # Exact 90-degree center(224,224) map sends (20,30) to (30,428).
        self.assertEqual([int(x[428, 30, 0]) for x in ref["H"][8:12]], [1, 2, 3, 4])
        self.assertEqual([x["angle_degrees"] for x in coords["rotations"]], list(export.ANGLES))
        _, query, _ = export.branch_views(geo, self.root, "normal", False)
        self.assertEqual(len(query["H"]), 4)
        self.assertEqual(export.view_hashes(query["H"]), export.view_hashes(high))


if __name__ == "__main__":
    unittest.main()
