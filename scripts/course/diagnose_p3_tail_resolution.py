#!/usr/bin/env python3
"""Describe frozen expert scores above the normal-fit maximum; no new detector."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    source = root / "research/outputs/course_p3_crossmodel_v1"
    output = root / "research/outputs/p3_direction_d041/tail_resolution.json"
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    read = lambda path: json.loads(path.read_text())
    receipt = read(source / "score_receipt.json")
    score_path = source / "scores/primary.json.gz"
    parameter_path = source / "parameters/primary.json"
    assert sha(score_path) == receipt["scores_sha256"]["primary"]
    assert sha(parameter_path) == receipt["parameters_sha256"]["primary"]
    with gzip.open(score_path, "rt") as stream:
        rows = json.load(stream)
    parameters = read(parameter_path)
    manifest_path = root / "research/outputs/course_p1p2/manifest.json"
    manifest = read(manifest_path)
    labels = {row["image"]: row["label"] for row in manifest["samples"]}
    results = []
    for configuration, classes in parameters.items():
        for class_name, parameter in classes.items():
            relevant = [r for r in rows if r["configuration"] == configuration
                        and r["class_name"] == class_name]
            fit_ids = set(parameter["normal_fit"])
            fit = [r for r in relevant if r["image"] in fit_ids]
            assert len(fit) == len(fit_ids) == 50
            maxima = {arm: max(r["scores"][arm] for r in fit)
                      for arm in ("AC_P", "AD_P")}
            counts = {}
            for name, selected in (
                ("test_normal", [r for r in relevant if r["role"] == "test"
                                 and labels[r["image"]] == 0]),
                ("test_anomaly", [r for r in relevant if r["role"] == "test"
                                  and labels[r["image"]] == 1]),
                ("normal_threshold", [r for r in relevant
                                      if r["image"] in parameter["normal_threshold"]]),
            ):
                assert selected
                counts[name] = {
                    "n": len(selected),
                    "strictly_above_fit_maximum": {
                        arm: sum(r["scores"][arm] > maxima[arm] for r in selected)
                        for arm in maxima
                    },
                    "both_experts_strictly_above_fit_maximum": sum(
                        all(r["scores"][arm] > maxima[arm] for arm in maxima)
                        for r in selected
                    ),
                }
            results.append({"configuration": configuration, "class_name": class_name,
                            "fit_count": 50, "frozen_expert_fit_maximum": maxima,
                            "counts": counts})
    aggregate = {}
    for role in ("test_normal", "test_anomaly", "normal_threshold"):
        aggregate[role] = {
            "n_pair_image_records": sum(r["counts"][role]["n"] for r in results),
            "strictly_above_fit_maximum": {
                arm: sum(r["counts"][role]["strictly_above_fit_maximum"][arm]
                         for r in results) for arm in ("AC_P", "AD_P")},
            "both_experts_strictly_above_fit_maximum": sum(
                r["counts"][role]["both_experts_strictly_above_fit_maximum"]
                for r in results),
        }
    document = {
        "status": "DESCRIPTIVE_FROZEN_SCORE_TAIL_DIAGNOSTIC",
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in
                          (score_path, parameter_path, manifest_path,
                           source / "score_receipt.json", Path(__file__).resolve())},
        "scope": "Primary only; 18 pair/classes; exposed development data.",
        "counts": results, "aggregate_repeated_seed_records": aggregate,
        "interpretation": [
            "A raw empirical CDF fitted to these 50 values saturates above their maximum.",
            "These are support-range counts, not a tested CDF fusion candidate or a score.",
            "Saturation discards tail magnitudes but does not by itself prove AUROC loss; ties among anomalies alone need not hurt AUROC.",
            "The fit data also fit P, so their empirical ranks are not automatically valid conformal p-values.",
            "AC is shared across seeds; aggregate counts repeat identical AC/test evidence three times.",
            "Conformal calibration of a final independently fitted score uses a separate threshold set.",
        ],
        "new_candidate_scores": False, "new_deployment_thresholds": False,
        "new_model_forward": 0, "gpu_used": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(aggregate, ensure_ascii=False))


if __name__ == "__main__":
    main()
