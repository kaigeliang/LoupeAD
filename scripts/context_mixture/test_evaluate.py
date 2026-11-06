"""Independent synthetic CPU checks; no pretrained weights or real data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

spec = importlib.util.spec_from_file_location("candidate_evaluator", Path(__file__).with_name("evaluate.py"))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


class ExactMetricsTests(unittest.TestCase):
    def compare(self, x, y):
        got = e.exact_pixel_metrics(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=bool))
        self.assertAlmostEqual(got["pixel_ap"], average_precision_score(y, x), places=13)
        self.assertAlmostEqual(got["pixel_auroc"], roc_auc_score(y, x), places=13)

    def test_exact_ties_negative_large_unbounded_energy(self):
        for x in ([0, 0, 0, 0, 0, 0], [-1, -1, 2, 9, 9, 1e15], [8, 7, 6, 5, 4, 3]):
            self.compare(x, [0, 1, 0, 1, 1, 0])

    def test_random_against_sklearn(self):
        rng = np.random.default_rng(171)
        for n in (3, 17, 512, 4096):
            y = rng.integers(0, 2, n).astype(bool)
            y[:2] = [False, True]
            for values in (rng.normal(size=n), rng.integers(-3, 4, n).astype(float)):
                self.compare(values, y)

    def test_chunk_boundary_tie_and_continuous(self):
        # Exercises multi-chunk accumulation and a long tie crossing the boundary.
        n = 2_000_021
        y = np.arange(n) % 7 == 0
        self.compare(np.arange(n, dtype=np.float64), y)
        x = np.zeros(n)
        x[:15] = 1
        self.compare(x, y)

    def test_reject_nonfinite_or_missing_label(self):
        for x, y in (([0, np.nan], [0, 1]), ([1, 2], [1, 1])):
            with self.assertRaises(ValueError):
                e.exact_pixel_metrics(np.array(x, float), np.array(y, bool))


class ReadoutTests(unittest.TestCase):
    def test_top1_floor_and_tie_without_gt(self):
        x = np.ones((10, 21), float)
        np.testing.assert_array_equal(e.top_indices(x), [0, 1])
        x[9, 20] = 9
        np.testing.assert_array_equal(e.top_indices(x), [209, 0])
        self.assertEqual(e.top1(x), 5)
        self.assertEqual(e.top1(np.array([[2.0]])), 2)

    def test_render_linear_components(self):
        rng = np.random.default_rng(33)
        r = rng.uniform(size=(14, 21)).astype(np.float64)
        c = np.full((14, 21), .4)
        keep = np.array([[True, False, True], [False, True, True]])
        rm, cm = e.postprocess(r, keep, (33, 49)), e.postprocess(c, keep, (33, 49))
        m = e.postprocess(r + c, keep, (33, 49))
        np.testing.assert_allclose(m, rm + cm, rtol=1e-14, atol=1e-14)
        # Entirely masked maps stay zero, without dropping their pixels.
        self.assertTrue(np.all(e.postprocess(r, np.zeros_like(keep), (33, 49)) == 0))

    def test_attribution_tied_peaks_kl_and_zero(self):
        gt = np.zeros((10, 10), bool)
        gt[0, 0] = True
        r, c = np.ones((10, 10)), np.ones((10, 10))
        a = e.attribution(r + c, r, c, gt, (14, 14))
        self.assertTrue(a["R_peak_gt_any"])
        self.assertFalse(a["R_peak_gt_all"])
        self.assertTrue(a["R_supported"])
        self.assertTrue(a["KL_dominated"])
        gt[0, 0] = False
        gt[9, 9] = True
        a = e.attribution(r + c, r, c, gt, (14, 14))
        self.assertTrue(a["R_peak_gt_any"])
        self.assertFalse(a["R_supported"])
        self.assertTrue(a["noGT_hotspot"])
        z = np.zeros((10, 10))
        a = e.attribution(z, z, z, gt, (14, 14))
        self.assertIsNone(a["R_top1_contribution"])
        self.assertFalse(a["KL_dominated"])
        self.assertFalse(a["R_supported"])

    def test_strict_threshold_and_paired_events(self):
        rows, attrs = [], {}
        for i, (label, candidate, other) in enumerate([(0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1)]):
            key = ("visa", "candle", str(i))
            attrs[key] = {"R_supported": True, "KL_dominated": False, "noGT_hotspot": False}
            for arm in e.ARMS:
                rows.append({"dataset": key[0], "class_name": key[1], "image": key[2], "arm": arm,
                             "label": label, "pred": candidate if arm == "ContextMixture" else other,
                             "score": 1., "threshold": 1.})
        pairs, summaries = e.paired_changes(rows, attrs)
        self.assertEqual(len(pairs), 4 * len(e.COMPARATORS))
        self.assertEqual({r["event"] for r in pairs}, {"new_fp", "removed_fp", "rescued", "lost"})
        self.assertTrue(all(r["R_supported_minus_all_new_FN"] == 0 for r in summaries))
        self.assertTrue(all(not r["local_evidence_net_miss_reduction_claim_allowed"] for r in summaries))
        ci = e.bootstrap(rows, repeats=2000)
        self.assertEqual(ci["repeats"], 2000)
        self.assertTrue(all(abs(z["candidate_minus_comparator"]["fp"]["bootstrap_mean"]) < .1 for z in ci["intervals"]))

    def test_gates_science_distinct_practical(self):
        macro = [{"arm": a, "pixel_ap": .5, "recall": .75, "fpr": .1, "fp": 10, "fn": 5} for a in e.ARMS]
        main = macro[e.ARMS.index("ContextMixture")]
        main.update(pixel_ap=.6, fpr=.115, fp=11, fn=4)
        pilot = [{"dataset": "visa", **r} for r in macro]
        g = e.gates(macro, pilot)
        self.assertTrue(g["scientific_pass"])
        self.assertFalse(g["practical_pass"])
        self.assertFalse(g["stage_b_authorized"])


def synthetic_fixture(out):
    scope, maps, scores, thresholds = [], [], [], {}
    for ds, cls in e.COHORTS:
        assets = {}
        sc = {"dataset": ds, "class_name": cls, "reference": [], "calibration": [], "test": [], "expected_assets": assets}
        for role, n in (("reference", 4), ("calibration", 20), ("test", 2)):
            for i in range(n):
                image = f"{cls}/{role}_{i}.png"
                label = int(role == "test" and i == 1)
                sc[role].append(image)
                mask = f"{cls}/mask_{i}.png" if label else None
                if label:
                    mask_path = out / "synthetic_data" / ds / mask
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    gt = np.zeros((8, 8), np.uint8)
                    gt[:4] = 255
                    cv2.imwrite(str(mask_path), gt)
                assets[image] = {"label": label, "size_wh": [8, 8], "image_sha256": hashlib.sha256((ds + image).encode()).hexdigest(),
                                 "mask": mask, "mask_sha256": e.sha(mask_path) if label else None}
                if role == "calibration":
                    scores.append({"dataset": ds, "class_name": cls, "image": image, "role": role,
                                   "scores": {a: float(i / 19 * 2) for a in e.ARMS}})
                if role == "test":
                    value = 1. if i == 0 else 5.
                    fine = {a: np.full((14, 14), value, dtype=np.float64) for a in e.NEW_ARMS}
                    fine.update(R=np.full((14, 14), value * .75), C=np.full((14, 14), value * .25),
                                keep_grid=np.ones((2, 2), bool), original_hw=np.array([8, 8]))
                    path = out / f"{ds}_{cls}_{i}.npz"
                    np.savez(path, **fine)
                    baseline = out / f"{ds}_{cls}_{i}_baseline.npz"
                    np.savez(baseline, **{a: np.full((8, 8), value, dtype=np.float64) for a in ("AD_official", "CropFusion_K", "LoFusion_K")})
                    maps.append({"dataset": ds, "class_name": cls, "image": image, "path": path.name, "sha256": e.sha(path),
                                 "baseline_path": baseline.name, "baseline_sha256": e.sha(baseline)})
                    ss = {a: value for a in e.ARMS}
                    # Official native patch score need not equal rendered map top1.
                    ss["AD_official"] += .04
                    scores.append({"dataset": ds, "class_name": cls, "image": image, "role": role, "scores": ss})
        scope.append(sc)
        thresholds[f"{ds}/{cls}"] = {a: float(np.quantile(np.linspace(0, 2, 20), .95, method="linear")) for a in e.ARMS}
    contract = {"stage": "development_replay", "scope": scope, "arms": e.ARMS}
    for name, value in (("contract.json", contract), ("scores.json", scores), ("maps.json", maps), ("thresholds.json", thresholds), ("scales.json", {}), ("assets.json", {})):
        e.save(out / name, value)
    e.save(out / "score_seal.json", {"status": "SEALED_BEFORE_GT_EVALUATION", "files": {n: e.sha(out / n) for n in e.REQUIRED_SEALED}, "workflow_deadline_unix": time.time() + 120})


class SealIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="synthetic-context-evaluator-")
        self.out = Path(self.tmp.name)
        synthetic_fixture(self.out)
        self.cohorts = patch.object(e, "COHORTS", {k: (1, 1) for k in e.COHORTS})
        self.cohorts.start()
        self.identity = patch.object(e, "SCOPE_IDENTITY_SHA256", e.scope_identity_sha(e.read(self.out / "contract.json")["scope"]))
        self.identity.start()
        self.paths = patch.object(e, "data_path", lambda ds, im: self.out / "synthetic_data" / ds / im)
        self.paths.start()

    def tearDown(self):
        self.paths.stop()
        self.identity.stop()
        self.cohorts.stop()
        self.tmp.cleanup()

    def reseal(self):
        seal = e.read(self.out / "score_seal.json")
        seal["files"] = {n: e.sha(self.out / n) for n in e.REQUIRED_SEALED}
        e.save(self.out / "score_seal.json", seal)

    def test_complete_exact_evaluation_no_real_gt(self):
        result = e.evaluate(self.out)
        self.assertEqual(len(result["summary"]), 48)
        for row in result["summary"]:
            self.assertEqual(row["fp"], 0)
            self.assertEqual(row["fn"], 0)
            # 32 defective pixels among the tied 64 anomalous-image pixels;
            # normal image has lower score. AP=.5 and ROC=5/6.
            self.assertAlmostEqual(row["pixel_ap"], .5)
            self.assertAlmostEqual(row["pixel_auroc"], 5 / 6)
        self.assertFalse(result["gates"]["scientific_pass"])
        self.assertTrue((self.out / "evaluation_seal.json").exists())
        attr = e.read(self.out / "rescues_attribution.json")
        for field in ("KL_dominated_rescues", "noGT_hotspot_rescues", "R_supported_rescues"):
            self.assertEqual(attr[field], [])
        self.assertFalse(list(self.out.glob(".exact-evaluation-*")))
        with self.assertRaises(ValueError):
            e.evaluate(self.out)

    def test_missing_seal_file_rejected_before_gt(self):
        seal = e.read(self.out / "score_seal.json")
        del seal["files"]["contract.json"]
        e.save(self.out / "score_seal.json", seal)
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "Seal omits"):
                e.evaluate(self.out)

    def test_wrong_stage_rejected_before_gt(self):
        c = e.read(self.out / "contract.json")
        c["stage"] = "transfer_after_gate"
        e.save(self.out / "contract.json", c)
        self.reseal()
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "Only stage A"):
                e.evaluate(self.out)

    def test_duplicate_score_rejected_before_gt(self):
        s = e.read(self.out / "scores.json")
        s.append(copy.deepcopy(s[0]))
        e.save(self.out / "scores.json", s)
        self.reseal()
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "Missing/duplicate/extra scores"):
                e.evaluate(self.out)

    def test_resealed_source_identity_change_rejected_before_gt(self):
        c = e.read(self.out / "contract.json")
        image = c["scope"][0]["test"][0]
        c["scope"][0]["expected_assets"][image]["image_sha256"] = "0" * 64
        e.save(self.out / "contract.json", c)
        self.reseal()
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "Frozen stage A"):
                e.evaluate(self.out)

    def test_changed_threshold_rejected_before_gt(self):
        t = e.read(self.out / "thresholds.json")
        t["visa/candle"]["ContextMixture"] += .01
        e.save(self.out / "thresholds.json", t)
        self.reseal()
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "q95 changed"):
                e.evaluate(self.out)

    def test_changed_map_rejected_before_gt(self):
        row = e.read(self.out / "maps.json")[0]
        with (self.out / row["path"]).open("ab") as f:
            f.write(b"tampered")
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(ValueError, "Map payload changed"):
                e.evaluate(self.out)

    def test_deadline_rejected_before_gt(self):
        seal = e.read(self.out / "score_seal.json")
        seal["workflow_deadline_unix"] = time.time() - 1
        e.save(self.out / "score_seal.json", seal)
        with patch.object(e, "load_gt", side_effect=AssertionError("GT opened")):
            with self.assertRaisesRegex(RuntimeError, "deadline"):
                e.evaluate(self.out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
