"""Mathematical and output-safety regression tests; no research run or images."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.research.check_defect_identifiability import (
    design_matrices, finite_difference_jacobian, inspect_case,
    photometric_stereo_schur, projected_information, run_preflight,
    tangent_basis, validate_protocol,
)


def case(lights, name="unit_fixture"):
    lights = np.asarray(lights, dtype=float)
    lights /= np.linalg.norm(lights, axis=1, keepdims=True)
    m = len(lights)
    return {"case_id": name, "normal": [0., 0., 1.], "albedo": .6,
            "lights": lights.tolist(), "gains": np.ones(m).tolist(),
            "measurement_covariance": (np.eye(m) * .01).tolist(),
            "context_calibration_covariance": (np.eye(m) * .002).tolist()}


def protocol():
    return {"schema_version": 1, "kind": "defect_identifiability_structural_preflight",
            "cases": [case([[1, 0, 1], [0, 1, 1], [-1, -.4, 1]])],
            "nuisance_modes": ["context_calibrated", "full_per_light_gain", "full_per_light_offset"],
            "shared_offset_options": [False, True], "finite_difference_steps": [1e-4, 1e-5, 1e-6],
            "tolerances": {"rank_rtol": 1e-10, "rank_atol": 1e-12,
                           "equivalence_atol": 1e-8, "equivalence_rtol": 1e-9,
                           "finite_difference_atol": 1e-7, "finite_difference_rtol": 1e-6}}


class IdentifiabilityTests(unittest.TestCase):
    def test_budget_and_geometric_nullspaces(self):
        p = protocol()
        fixtures = [
            (case([[1, 0, 1], [0, 1, 1]]), 1),
            (case([[1, 0, 1], [0, 1, 1], [-1, -.4, 1]]), 2),
            (case([[1, 0, 1], [-1, 0, 1], [.2, 0, 1]]), 1),
            (case([[1, 0, 1], [0, 1, 1], [-1, -.4, 1], [.2, -.7, 1]]), 2),
        ]
        for c, expected in fixtures:
            r = inspect_case(c, "context_calibrated", False, p)
            self.assertEqual(r["identifiable_shape_rank"], expected)
            self.assertTrue(r["all_checks_passed"])

    def test_per_light_exposure_erases_all_local_information(self):
        p = protocol()
        for lights in ([[1, 0, 1], [0, 1, 1]],
                       [[1, 0, 1], [0, 1, 1], [-1, -.4, 1]],
                       [[1, 0, 1], [0, 1, 1], [-1, -.4, 1], [.2, -.7, 1]]):
            for mode in ("full_per_light_gain", "full_per_light_offset"):
                for shared in (False, True):
                    r = inspect_case(case(lights), mode, shared, p)
                    self.assertEqual(r["identifiable_shape_rank"], 0)
                    self.assertTrue(r["all_checks_passed"])

    def test_shared_offset_consumes_a_separate_dimension(self):
        p = protocol()
        c3 = case([[1, 0, 1], [0, 2, 1], [-1, -.4, 1]])
        c4 = case([[1, 0, 1], [0, 2, 1], [-1, -.4, 1], [.2, -.7, 1]])
        for c, expected in ((c3, 1), (c4, 2)):
            r = inspect_case(c, "context_calibrated", True, p)
            self.assertEqual(r["nuisance_rank"], 2)
            self.assertEqual(r["identifiable_shape_rank"], expected)
            self.assertTrue(r["all_checks_passed"])

    def test_whitening_and_measurement_unit_invariance(self):
        c = case([[1, 0, 1], [0, 2, 1], [-1, -.4, 1], [.2, -.7, 1]])
        c["measurement_covariance"] = [[.02, .003, 0, 0], [.003, .01, .002, 0],
                                       [0, .002, .04, .001], [0, 0, .001, .03]]
        b, a, extra, cov = design_matrices(c, "context_calibrated", True)
        f, _, _ = projected_information(b, a, cov, 1e-10, 1e-12)
        # Arbitrary per-channel change of measurement units must preserve Fisher.
        scale = np.diag([.1, 3, 2, 8])
        changed, _, _ = projected_information(scale @ b, scale @ a, scale @ cov @ scale.T, 1e-10, 1e-12)
        np.testing.assert_allclose(f, changed, atol=1e-10, rtol=1e-10)
        schur = photometric_stereo_schur(c, extra, cov, 1e-10, 1e-12)
        np.testing.assert_allclose(f, schur, atol=1e-10, rtol=1e-10)

    def test_independent_sphere_finite_difference_all_parameters(self):
        c = protocol()["cases"][0]
        c["gains"] = [.8, 1.2, 1.05]
        for mode in protocol()["nuisance_modes"]:
            for shared in (False, True):
                b, a, _, _ = design_matrices(c, mode, shared)
                numerical = finite_difference_jacobian(c, mode, shared, 1e-6)
                np.testing.assert_allclose(numerical, np.column_stack((a, b)), atol=1e-9, rtol=1e-8)
        t = tangent_basis(np.array([0., 0., 1.]))
        np.testing.assert_allclose(t.T @ t, np.eye(2), atol=1e-14)

    def test_ill_conditioned_nuisance_rank_disagreement_fails_verification(self):
        z = np.array([.7, .7 + 5e-9, .7 - 5e-9])
        xy = np.sqrt(1 - z * z)
        c = case([[xy[0], 0, z[0]], [0, xy[1], z[1]], [-xy[2], 0, z[2]]])
        result = inspect_case(c, "context_calibrated", True, protocol())
        self.assertFalse(result["nuisance_rank_agreement"])
        self.assertFalse(result["all_checks_passed"])

    def test_invalid_geometry_and_covariance_rejected(self):
        for mutate in (
            lambda p: p["cases"][0].update(normal=[0, 0, 2]),
            lambda p: p["cases"][0].update(lights=[[1, 0, 0]] * 3),
            lambda p: p["cases"][0].update(measurement_covariance=(-np.eye(3)).tolist()),
        ):
            p = protocol()
            mutate(p)
            with self.assertRaises(ValueError):
                validate_protocol(p)

    def test_immutable_outputs_and_honest_scientific_status(self):
        with tempfile.TemporaryDirectory(prefix="identifiability-unit-") as folder:
            root = Path(folder)
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol()))
            result = run_preflight(path, root / "run")
            self.assertEqual(result["verification_status"], "ENGINEERING_VERIFIED")
            self.assertTrue(result["engineering_verified"])
            self.assertEqual(result["criterion_status"], "NO_GO_AS_DISTINCT_CRITERION")
            self.assertEqual(result["modified_criterion_status"], "MODIFIED_CRITERION_NOT_ESTABLISHED")
            self.assertFalse(result["detection_benefit_established"])
            before = {f.name: f.read_bytes() for f in (root / "run").iterdir()}
            with self.assertRaises(FileExistsError):
                run_preflight(path, root / "run")
            self.assertEqual(before, {f.name: f.read_bytes() for f in (root / "run").iterdir()})
            provenance = json.loads((root / "run" / "provenance.json").read_text())
            self.assertEqual(len(provenance["source_sha256"]), 64)
            self.assertEqual(len(provenance["protocol_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
