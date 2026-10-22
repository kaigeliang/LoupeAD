#!/usr/bin/env python3
"""Freeze normal-only ID budgets for a proposed calibration study; no scores."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from scipy.stats import beta


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    source = root / "research/outputs/course_p3_crossmodel_v1"
    manifest_path = root / "research/outputs/course_p1p2/manifest.json"
    split_path = source / "normal_splits.json"
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    splits = json.loads(split_path.read_text())
    protocol = json.loads((source / "execution_protocol.json").read_text())
    assert sha(manifest_path) == protocol["source_sha256"][str(manifest_path.relative_to(root))]
    assert sha(split_path) == protocol["source_sha256"][str(split_path.relative_to(root))]
    samples = {r["image"]: r for r in manifest["samples"]}
    prefix = "p3-calibration-budget-d041|"
    classes = {}
    for cls, record in manifest["classes"].items():
        references = {image for shots in record["references"].values()
                      for images in shots.values() for image in images}
        train = set(record["train"])
        calibration = set(record["calibration"])
        validation = {r["image"] for r in manifest["samples"]
                      if r["class_name"] == cls and r["role"] == "validation"}
        test = set(record["test"])
        assert len(calibration) == 100 and len(validation) == 64
        assert not (train & (calibration | validation | test))
        assert references <= train
        eligible = train - references
        selected = sorted(eligible, key=lambda image: hashlib.sha256(
            (prefix + image).encode()).hexdigest())[:153]
        assert len(selected) == 153
        assert all(samples[image]["label"] == 0 for image in selected)
        for split in splits.values():
            fit = set(split[cls]["normal_fit"])
            threshold = set(split[cls]["normal_threshold"])
            assert len(fit) == len(threshold) == 50
            assert fit | threshold == calibration and not fit & threshold
            assert not (set(selected) & (fit | threshold | validation | references | test))
            assert len(threshold | set(selected)) == 203
        classes[cls] = {
            "train_pool": len(train), "reference_union_excluded": len(references),
            "eligible_train_normals": len(eligible), "additional_threshold_ids": selected,
            "original_calibration_ids": sorted(calibration),
            "held_out_normal_audit_ids": sorted(validation),
            "fit_per_split": 50, "threshold_per_split": 203,
            "unique_target_normal_adaptation_budget": 253,
            "normal_audit_count": 64,
        }
    math = []
    for n, k, name in [(50, 49, "historical"), (203, 196, "matched_tail_primary"),
                        (203, 194, "nominal_5pct_secondary")]:
        a = n + 1 - k
        distribution = beta(a, k)
        math.append({"name": name, "n_threshold": n, "one_based_rank": k,
                     "strict_exceedance": True,
                     "continuous_iid_marginal_tail_exact": str(Fraction(a, n + 1)),
                     "mean": float(distribution.mean()), "sd": float(distribution.std()),
                     "FPR_95pct_quantile": float(distribution.ppf(.95)),
                     "probability_FPR_at_most_5pct": float(distribution.cdf(.05))})
    assert Fraction(2, 51) == Fraction(8, 204)
    document = {
        "status": "PLANNED_IDS_ONLY_NO_FEATURE_EXTRACTION_OR_NEW_THRESHOLDS",
        "decision": "D041", "hash_selection_prefix": prefix,
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in
                          (manifest_path, split_path, source / "execution_protocol.json",
                           Path(__file__).resolve())},
        "primary_score": "existing frozen E_mean; same 50 fit normals and expert transforms",
        "reference": "unchanged K4 seed17/29/43; no new normal joins memory banks",
        "classes": classes, "order_statistic_theory": math,
        "theory_assumptions": "Continuous iid normal scores, independently fixed score fitting. Ties are conservative; dataset shift and development selection are not covered.",
        "discrete_alpha_note": "Primary rank196 is an explicitly more conservative order statistic than nominal alpha=.05 rank194; it matches historical effective tail 2/51 exactly. Hardcode integer ranks.",
        "extra_normal_images": 918,
        "planned_encoder_forwards_for_extra_calibration": {"AC": 918, "DINO_shared_across_seeds": 918},
        "conditional_audit_images": 384,
        "planned_conditional_audit_encoder_forwards": {"AC": 384, "DINO_shared_across_seeds": 384},
        "new_model_forward": 0, "gpu_used": False, "new_candidate_score_or_threshold_computed": False,
        "budget_warning": "253 adapted target normals, not the previous 100-normal budget and not strict K4-only. Train pool was used by historical P1 AE; no independence claim for that model.",
        "execution_boundary": "New calibration extraction is a separately proposed GPU phase, not the failed D040 conditional audit. No GPU phase is started by this plan.",
    }
    output = root / "research/outputs/p3_direction_d041/normal_budget_plan.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": document["status"], "extra_normal_images": 918,
                      "eligible_per_class": {c: x["eligible_train_normals"] for c, x in classes.items()},
                      "rank_theory": math}))


if __name__ == "__main__":
    main()
