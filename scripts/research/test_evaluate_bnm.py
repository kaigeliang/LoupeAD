"""Regression checks for BNM evaluation, tied scores, weighted oracles and pairing."""
import unittest
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

from evaluate_bnm import (ARMS, component_descriptors, exact_metrics, histogram_metrics,
                          image_bootstrap, oracle_threshold, region_observations,
                          score_histogram, tail_sample, evaluate, sha256, verify_inputs)
import evaluate_bnm


class EvaluationTests(unittest.TestCase):
    def test_auc_and_ap_ties_match_pairwise_and_group_definition(self):
        y = np.array([0, 1, 0, 1, 1, 0, 1])
        scores = np.array([0.2, 0.2, 0.2, 0.8, 0.8, 0.7, 1.0])
        result = exact_metrics(y, scores)
        positive, negative = scores[y == 1], scores[y == 0]
        delta = positive[:, None] - negative[None, :]
        expected_auc = np.mean((delta > 0) + .5 * (delta == 0))
        expected_ap = 0.0
        for value in np.unique(scores)[::-1]:
            selected = scores >= value
            expected_ap += np.sum((scores == value) & (y == 1)) / np.sum(y) * np.mean(y[selected])
        self.assertAlmostEqual(result["auroc"], expected_auc)
        self.assertAlmostEqual(result["ap"], expected_ap)

    def test_histogram_counts_include_normal_images_and_boundaries(self):
        score = np.array([[0, 0.25, 1], [0.5, 2, 1.5]], dtype=np.float32)
        mask = np.array([[0, 1, 1], [0, 1, 0]], dtype=bool)
        p, n = score_histogram(score, mask, 8)
        self.assertEqual(int(p.sum()), 3)
        self.assertEqual(int(n.sum()), 3)
        actual = histogram_metrics(p, n)
        exact = exact_metrics(mask, score)
        self.assertAlmostEqual(actual["auroc"], exact["auroc"])
        self.assertAlmostEqual(actual["ap"], exact["ap"])
        with self.assertRaises(ValueError):
            score_histogram(np.array([2.1]), np.array([0]), 8)

    def test_weighted_tail_oracle_matches_full_unequal_image_search(self):
        rng = np.random.default_rng(431)
        for sizes in ([19, 31, 13], [100, 9, 43], [10, 10]):
            images = [rng.integers(0, 20, size=n).astype(np.float32) / 10 for n in sizes]
            alpha = .13
            actual = oracle_threshold([tail_sample(v, len(images), alpha) for v in images], alpha)
            candidates = np.unique(np.r_[np.float32(0), np.concatenate(images)])
            feasible = [t for t in candidates if np.mean([np.mean(v > t) for v in images]) <= alpha]
            expected = min(feasible)
            self.assertEqual(actual["threshold"], expected)
            self.assertLessEqual(actual["mean_normal_fp"], alpha)
            if expected > 0:
                self.assertGreater(actual["predecessor_mean_normal_fp_lower_bound"], alpha)

    def test_oracle_retains_massive_ties_and_zero_boundary(self):
        images = [np.zeros(1000, dtype=np.float32), np.zeros(1500, dtype=np.float32)]
        result = oracle_threshold([tail_sample(v, 2) for v in images])
        self.assertEqual(result["threshold"], 0)
        self.assertEqual(result["mean_normal_fp"], 0)
        images[0][-2:] = 1
        result = oracle_threshold([tail_sample(v, 2) for v in images])
        self.assertEqual(result["threshold"], 0)
        self.assertAlmostEqual(result["mean_normal_fp"], .001)

    def test_component_identity_coverage_and_diagonal_connection(self):
        mask = np.zeros((7, 9), dtype=bool)
        mask[0, 0] = mask[1, 1] = True
        mask[5, 6:8] = True
        ids, descriptors = component_descriptors(mask)
        self.assertEqual(len(descriptors), 2)
        scores = np.zeros_like(mask, dtype=np.float32)
        scores[0, 0] = 1
        rows = region_observations(scores, .5, ids, descriptors, image_alarm=False)
        self.assertEqual(rows[0]["coverage"], .5)
        self.assertTrue(rows[0]["hit"])
        self.assertFalse(rows[0]["joint_hit"])
        self.assertEqual(rows[1]["coverage"], 0)

    def test_bootstrap_keeps_seed_pairing_and_identical_arm_contrast_zero(self):
        rows = []
        for cls in ("capsules", "cashew"):
            for seed in (0, 1, 2):
                for source in range(8):
                    for arm in ARMS:
                        # All arms identical: every paired contrast must be exactly zero.
                        rows.append({"class_name": cls, "seed": seed, "id": str(source),
                                     "label": int(source >= 4), "arm": arm,
                                     "image_score": ((source * 3 + seed) % 7) / 7,
                                     "image_alarm": ((source * 3 + seed) % 7) / 7 > .5})
        result = image_bootstrap(rows, ["capsules", "cashew"], [0, 1, 2])
        self.assertEqual(result["repeats"], 2000)
        for value in result["contrasts"].values():
            self.assertEqual(value["image_auroc_delta"], 0)
            self.assertEqual(value["ci95"], [0, 0])
            self.assertEqual(value["ci98_75_bonferroni_four"], [0, 0])
            for field in ("image_fpr", "image_fnr"):
                self.assertEqual(value[field]["delta"], 0)
                self.assertEqual(value[field]["ci95"], [0, 0])

    @unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("PIL"),
                         "Full native evaluator needs OpenCV and Pillow")
    def test_sealed_end_to_end_and_tamper_rejection(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix="bnm-evaluator-test-") as directory:
            root = Path(directory)
            predictions = root / "predictions"
            predictions.mkdir()
            masks = root / "masks"
            masks.mkdir()
            protocol = {"status": "FROZEN", "evaluator_sha256": sha256(evaluate_bnm.__file__),
                        "arms": ARMS, "seeds": [0, 1, 2], "classes": ["capsules", "cashew"],
                        "data_root": str(root)}
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol))
            rows = []
            for cls in protocol["classes"]:
                for role, total in (("cal", 20), ("query", 64)):
                    for source in range(total):
                        abnormal = role == "query" and source >= 32
                        source_id = f"{cls}/{role}/{source:03}"
                        mask_name, mask_hash = None, None
                        if abnormal:
                            mask_name = f"masks/{cls}_{source}.png"
                            mask = np.zeros((8, 10), dtype=np.uint8)
                            mask[2:6, 3:7] = 255
                            Image.fromarray(mask).save(root / mask_name)
                            mask_hash = sha256(root / mask_name)
                        for seed in protocol["seeds"]:
                            filename = f"{cls}_{role}_{source}_{seed}.npz"
                            value = (1 if abnormal else .05) + source / 1000
                            grid = np.full((5, 2, 3), value, dtype=np.float64)
                            np.savez(predictions / filename, grid_scores=grid,
                                     image_scores=np.full(5, value), native_hw=np.array([8, 10]), grid_hw=np.array([2, 3]))
                            rows.append({"id": source_id, "image": source_id + ".jpg", "class_name": cls,
                                         "role": role, "label": int(abnormal), "mask": mask_name,
                                         "mask_sha256": mask_hash, "seed": seed, "file": filename,
                                         "sha256": sha256(predictions / filename)})
            manifest = predictions / "manifest.json"
            manifest.write_text(json.dumps(rows))
            seal = root / "prediction_seal.json"
            seal.write_text(json.dumps({"manifest_sha256": sha256(manifest),
                                        "protocol_sha256": sha256(protocol_path), "gt_masks_decoded": 0}))
            summary = evaluate(root, protocol_path, root / "evaluation")
            self.assertEqual(summary["arms"]["bnm"]["macro"]["image_auroc"]["mean"], 1.0)
            self.assertEqual(len(json.loads((root / "evaluation/calibration_scores.json").read_text())), 600)
            for counts in summary["paired_gain_loss"].values():
                self.assertTrue(all(v == 0 for v in counts.values()))
            receipt = json.loads((root / "evaluation/receipt.json").read_text())
            self.assertEqual(receipt["image_records"], 1920)
            self.assertEqual(receipt["metric_groups"], 30)
            with self.assertRaises(ValueError):
                evaluate(root, protocol_path, root / "evaluation")
            mask_file = root / next(r["mask"] for r in rows if r["label"])
            mask_file.write_bytes(b"tampered mask")
            with self.assertRaisesRegex(ValueError, "Mask SHA mismatch before GT decoding"):
                verify_inputs(root, protocol_path)


if __name__ == "__main__":
    unittest.main()
