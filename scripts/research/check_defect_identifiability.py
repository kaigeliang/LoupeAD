"""Structural CPU preflight for local Lambertian defect identifiability.

This checks algebra and numerical implementations, not a learned detector or real
defect performance. Measurements are linear, unsaturated irradiance in a common
unit; albedo and gains are dimensionless, offsets share the irradiance unit, and
tangent-normal parameters are dimensionless local angular coordinates (radians
to first order). Covariances have squared irradiance units.

Usage: python scripts/research/check_defect_identifiability.py \
    --protocol protocol.json --out /a/new/immutable/output/directory
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np


MODES = ("context_calibrated", "full_per_light_gain", "full_per_light_offset")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tangent_basis(normal: np.ndarray) -> np.ndarray:
    """An orthonormal tangent basis; no fitted information or random choices."""
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    return np.column_stack((first, np.cross(normal, first)))


def _matrix(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}")
    return a


def validate_protocol(protocol: dict) -> None:
    if protocol.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    if protocol.get("kind") != "defect_identifiability_structural_preflight":
        raise ValueError("unexpected protocol kind")
    cases = protocol["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
        raise ValueError("1..64 explicit cases required")
    modes = protocol["nuisance_modes"]
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError("invalid or duplicate nuisance_modes")
    offsets = protocol["shared_offset_options"]
    if not offsets or len(set(offsets)) != len(offsets) or any(type(v) is not bool for v in offsets):
        raise ValueError("shared_offset_options must contain distinct booleans")
    steps = protocol["finite_difference_steps"]
    if not steps or len(steps) > 8 or any(not np.isfinite(s) or not 0 < s <= 0.01 for s in steps):
        raise ValueError("1..8 finite difference steps in (0, 0.01] required")
    tol = protocol["tolerances"]
    for key in ("rank_rtol", "rank_atol", "equivalence_atol", "equivalence_rtol",
                "finite_difference_atol", "finite_difference_rtol"):
        if not np.isfinite(tol[key]) or not 0 < tol[key] < 0.01:
            raise ValueError(f"invalid tolerance: {key}")
    names = set()
    for case in cases:
        name = case["case_id"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("case_id must be a unique nonempty string")
        names.add(name)
        m = len(case["lights"])
        if m not in (2, 3, 4):
            raise ValueError("only budgets 2, 3, 4 are in scope")
        n = _matrix(case["normal"], (3,), "normal")
        lights = _matrix(case["lights"], (m, 3), "lights")
        gains = _matrix(case["gains"], (m,), "gains")
        if not np.isclose(np.linalg.norm(n), 1, rtol=0, atol=1e-10):
            raise ValueError("normal must already be unit length")
        if not np.allclose(np.linalg.norm(lights, axis=1), 1, rtol=0, atol=1e-10):
            raise ValueError("light directions must already be unit length")
        if np.any(lights @ n <= 0.05):
            raise ValueError("all lights must be away from the shadow boundary (dot > 0.05)")
        if np.any(gains <= 0) or not np.isfinite(case["albedo"]) or not 0 < case["albedo"] <= 1:
            raise ValueError("positive gains and albedo in (0, 1] required")
        covs = []
        for key in ("measurement_covariance", "context_calibration_covariance"):
            cov = _matrix(case[key], (m, m), key)
            if not np.allclose(cov, cov.T, rtol=0, atol=1e-12):
                raise ValueError(f"{key} must be symmetric")
            if np.linalg.eigvalsh(cov).min() < -1e-12:
                raise ValueError(f"{key} must be positive semidefinite")
            covs.append(cov)
        np.linalg.cholesky(covs[0] + covs[1])


def design_matrices(case: dict, mode: str, shared_offset: bool):
    """Return shape and nuisance Jacobians in original measurement units.

    context_calibrated has no free per-light exposure parameters: their residual
    uncertainty is the supplied independent-context calibration covariance.
    The two full_per_light modes instead introduce unconstrained local exposure
    parameters. Gain parameters are log-gain increments.
    """
    n = np.asarray(case["normal"], dtype=np.float64)
    lights = np.asarray(case["lights"], dtype=np.float64)
    gains = np.asarray(case["gains"], dtype=np.float64)
    rho = float(case["albedo"])
    scaled_lights = gains[:, None] * lights
    q = scaled_lights @ n
    shape = rho * scaled_lights @ tangent_basis(n)
    extras = []
    if shared_offset:
        extras.append(np.ones((len(lights), 1)))
    if mode == "full_per_light_gain":
        extras.append(np.diag(rho * q))
    elif mode == "full_per_light_offset":
        extras.append(np.eye(len(lights)))
    elif mode != "context_calibrated":
        raise ValueError(f"unsupported mode: {mode}")
    extra = np.column_stack(extras) if extras else np.empty((len(lights), 0))
    nuisance = np.column_stack((q, extra))
    covariance = (np.asarray(case["measurement_covariance"], dtype=np.float64)
                  + np.asarray(case["context_calibration_covariance"], dtype=np.float64))
    return shape, nuisance, extra, covariance


def projected_information(shape, nuisance, covariance, rank_rtol, rank_atol):
    """Whiten first; Euclidean projection of unwhitened data is incorrect."""
    chol = np.linalg.cholesky(covariance)
    b = np.linalg.solve(chol, shape)
    a = np.linalg.solve(chol, nuisance)
    u, singular, _ = np.linalg.svd(a, full_matrices=False)
    cutoff = max(rank_atol, rank_rtol * float(singular[0]))
    nuisance_rank = int(np.sum(singular > cutoff))
    basis = u[:, :nuisance_rank]
    residual = b - basis @ (basis.T @ b)
    # Use the original shape scale, never the near-zero projected scale.
    bscale = float(np.linalg.svd(b, compute_uv=False)[0])
    shape_cutoff = max(rank_atol, rank_rtol * bscale)
    shape_rank = int(np.sum(np.linalg.svd(residual, compute_uv=False) > shape_cutoff))
    return residual.T @ residual, nuisance_rank, shape_rank


def photometric_stereo_schur(case, extra, covariance, rank_rtol, rank_atol,
                             *, return_diagnostics=False):
    """Independent route via Cartesian scaled-normal beta = rho * n.

    Build PS Fisher information in (beta_x, beta_y, beta_z, extras), change to
    (albedo, extras, tangent-normal) coordinates, then eliminate nuisance by the
    Schur complement. This function never calls the projection implementation.
    """
    n = np.asarray(case["normal"], dtype=np.float64)
    lights = np.asarray(case["lights"], dtype=np.float64)
    gains = np.asarray(case["gains"], dtype=np.float64)
    ps_jacobian = np.column_stack((gains[:, None] * lights, extra))
    ps_fisher = ps_jacobian.T @ np.linalg.solve(covariance, ps_jacobian)
    k = extra.shape[1]
    change = np.zeros((3 + k, 1 + k + 2))
    change[:3, 0] = n
    change[:3, 1 + k:] = float(case["albedo"]) * tangent_basis(n)
    change[3:, 1:1 + k] = np.eye(k)
    fisher = change.T @ ps_fisher @ change
    nuisance = fisher[:1 + k, :1 + k]
    cross = fisher[:1 + k, 1 + k:]
    # Eigh on the nuisance Gram matrix is independent of the SVD projector.
    values, vectors = np.linalg.eigh((nuisance + nuisance.T) / 2)
    largest = float(np.max(np.abs(values)))
    # Match the squared singular-value threshold, with a machine-roundoff floor
    # for an explicitly formed (possibly redundant) nuisance Gram matrix.
    cutoff = max(rank_atol ** 2, rank_rtol ** 2 * largest,
                 16 * np.finfo(np.float64).eps * nuisance.shape[0] * largest)
    keep = values > cutoff
    inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
    result = fisher[1 + k:, 1 + k:] - cross.T @ inverse @ cross
    result = (result + result.T) / 2
    if return_diagnostics:
        return result, {"nuisance_gram_eigenvalues": values.tolist(),
                        "nuisance_gram_cutoff": cutoff,
                        "retained_nuisance_rank": int(np.sum(keep)),
                        "roundoff_floor_rule": "16 * float64_eps * nuisance_dimension * largest_abs_eigenvalue"}
    return result


def render_local(case, mode, shared_offset, parameters):
    """Exact normalized-sphere renderer used only for finite differences."""
    n = np.asarray(case["normal"], dtype=np.float64)
    lights = np.asarray(case["lights"], dtype=np.float64)
    gains = np.asarray(case["gains"], dtype=np.float64).copy()
    rho = float(case["albedo"]) + parameters[0]
    i = 1
    offset = np.zeros(len(lights))
    if shared_offset:
        offset += parameters[i]
        i += 1
    if mode == "full_per_light_gain":
        gains *= np.exp(parameters[i:i + len(lights)])
        i += len(lights)
    elif mode == "full_per_light_offset":
        offset += parameters[i:i + len(lights)]
        i += len(lights)
    elif mode != "context_calibrated":
        raise ValueError(f"unsupported mode: {mode}")
    changed = n + tangent_basis(n) @ parameters[i:i + 2]
    changed /= np.linalg.norm(changed)
    return gains * rho * (lights @ changed) + offset


def finite_difference_jacobian(case, mode, shared_offset, step):
    shape, nuisance, _, _ = design_matrices(case, mode, shared_offset)
    count = nuisance.shape[1] + shape.shape[1]
    columns = []
    for j in range(count):
        perturbation = np.zeros(count)
        perturbation[j] = step
        columns.append((render_local(case, mode, shared_offset, perturbation)
                        - render_local(case, mode, shared_offset, -perturbation)) / (2 * step))
    return np.column_stack(columns)


def inspect_case(case, mode, shared_offset, protocol):
    tol = protocol["tolerances"]
    b, a, extra, covariance = design_matrices(case, mode, shared_offset)
    info, nuisance_rank, shape_rank = projected_information(
        b, a, covariance, tol["rank_rtol"], tol["rank_atol"])
    schur, schur_diagnostics = photometric_stereo_schur(
        case, extra, covariance, tol["rank_rtol"], tol["rank_atol"], return_diagnostics=True)
    rank_agreement = nuisance_rank == schur_diagnostics["retained_nuisance_rank"]
    error = float(np.max(np.abs(info - schur)))
    scale = max(float(np.max(np.abs(info))), float(np.max(np.abs(schur))), 1.0)
    equivalent = bool(np.allclose(info, schur, atol=tol["equivalence_atol"],
                                  rtol=tol["equivalence_rtol"]))
    analytic_jacobian = np.column_stack((a, b))
    fd = []
    for step in protocol["finite_difference_steps"]:
        numerical = finite_difference_jacobian(case, mode, shared_offset, step)
        fd.append({"step": step,
                   "max_abs_error": float(np.max(np.abs(numerical - analytic_jacobian))),
                   "passed": bool(np.allclose(numerical, analytic_jacobian,
                                              atol=tol["finite_difference_atol"],
                                              rtol=tol["finite_difference_rtol"]))})
    budget = len(case["lights"])
    rank_bound = min(2, budget - nuisance_rank)
    joint = np.column_stack((a, b))
    joint_singular = np.linalg.svd(joint, compute_uv=False)
    joint_cutoff = max(tol["rank_atol"], tol["rank_rtol"] * float(joint_singular[0]))
    joint_rank = int(np.sum(joint_singular > joint_cutoff))
    # Independent rank identity verifies positive ranks as well as upper bounds.
    expected_rank = joint_rank - nuisance_rank
    structural_pass = (shape_rank <= rank_bound and shape_rank == expected_rank
                       and (mode == "context_calibrated" or shape_rank == 0))
    return {"case_id": case["case_id"], "budget": budget, "mode": mode,
            "shared_offset": shared_offset, "nuisance_rank": nuisance_rank,
            "identifiable_shape_rank": shape_rank, "shape_rank_upper_bound": rank_bound,
            "joint_design_rank": joint_rank, "shape_rank_from_joint_design": expected_rank,
            "schur_diagnostics": schur_diagnostics,
            "nuisance_rank_agreement": bool(rank_agreement),
            "shape_information": info.tolist(), "photometric_stereo_schur": schur.tolist(),
            "information_eigenvalues": np.linalg.eigvalsh(info).tolist(),
            "equivalence_max_abs_error": error, "equivalence_scaled_error": error / scale,
            "equivalence_passed": equivalent, "finite_differences": fd,
            "structural_checks_passed": bool(structural_pass),
            "all_checks_passed": bool(equivalent and structural_pass and rank_agreement
                                      and all(x["passed"] for x in fd))}


def _write_json(path: Path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def run_preflight(protocol_path: Path, output: Path) -> dict:
    protocol_path, output = Path(protocol_path), Path(output)
    raw_protocol = protocol_path.read_bytes()
    protocol = json.loads(raw_protocol)
    validate_protocol(protocol)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite any existing output: {output}")
    source_path = Path(__file__).resolve()
    source_hash = sha256(source_path.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        with (output / "protocol.json").open("xb") as handle:
            handle.write(raw_protocol)
        rows = [inspect_case(case, mode, offset, protocol)
                for case in protocol["cases"] for mode in protocol["nuisance_modes"]
                for offset in protocol["shared_offset_options"]]
        _write_json(output / "cases.json", rows)
        csv_keys = ["case_id", "budget", "mode", "shared_offset", "nuisance_rank",
                    "identifiable_shape_rank", "shape_rank_upper_bound", "equivalence_max_abs_error",
                    "equivalence_scaled_error", "equivalence_passed", "structural_checks_passed", "all_checks_passed"]
        with (output / "cases.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        all_pass = all(row["all_checks_passed"] for row in rows)
        all_equivalent = all(row["equivalence_passed"] for row in rows)
        summary = {"evidence_type": "STRUCTURAL_ANALYTICAL_NUMERICAL_PREFLIGHT",
                   "case_count": len(protocol["cases"]), "case_variant_count": len(rows),
                   "verification_status": "ENGINEERING_VERIFIED" if all_pass else "FAIL",
                   "engineering_verified": all_pass,
                   "criterion_status": "NO_GO_AS_DISTINCT_CRITERION" if all_pass and all_equivalent else "NUMERICAL_EQUIVALENCE_UNRESOLVED",
                   "modified_criterion_status": "MODIFIED_CRITERION_NOT_ESTABLISHED",
                   "max_equivalence_abs_error": max(row["equivalence_max_abs_error"] for row in rows),
                   "max_finite_difference_abs_error": max(fd["max_abs_error"] for row in rows for fd in row["finite_differences"]),
                   "model_training_run": False, "real_images_used": False, "detection_benefit_established": False,
                   "limits": ["Local unshadowed Lambertian model only; no real-data transfer or universal defect certificate.",
                              "Context calibration covariance is supplied, not estimated or validated on images.",
                              "Projected shape information equals standard photometric-stereo nuisance-marginalized Fisher information.",
                              "A numerical mismatch is unresolved verification, never evidence of methodological novelty."]}
        _write_json(output / "summary.json", summary)
        if sha256(source_path.read_bytes()) != source_hash or protocol_path.read_bytes() != raw_protocol:
            raise RuntimeError("source or protocol changed during preflight")
        _write_json(output / "provenance.json", {
            "source_path": str(source_path), "source_sha256": source_hash,
            "protocol_path": str(protocol_path.resolve()), "protocol_sha256": sha256(raw_protocol),
            "python_version": platform.python_version(), "python_executable": sys.executable,
            "numpy_version": np.__version__, "platform": platform.platform(), "dtype": "float64",
            "started_at_utc": started_at, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.monotonic() - start,
            "output_sha256": {name: sha256((output / name).read_bytes())
                              for name in ("protocol.json", "cases.json", "cases.csv", "summary.json")}})
        return summary
    except Exception as exc:
        _write_json(output / "failure.json", {"type": type(exc).__name__, "error": str(exc),
                                             "source_sha256": source_hash, "protocol_sha256": sha256(raw_protocol)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = run_preflight(args.protocol, args.out)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if summary["engineering_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
