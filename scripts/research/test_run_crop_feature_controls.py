"""CPU-only synthetic checks; no real features, images, labels or CUDA."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import run_crop_feature_controls as run


def config(**kw):
    return {"max_wall_seconds": 60, "query_chunk": 3, "bank_chunk": 5,
            "max_similarity_bytes": 4096, "max_host_working_bytes": 2**30, **kw}


def unit_rows(n, d, seed):
    a = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def small_plan():
    return {"groups": {"c": {"normal_fit": [f"f{i}" for i in range(50)],
                              "normal_threshold": [f"t{i}" for i in range(50)], "references": {"17": ["r0", "r1", "r2", "r3"]}}},
            "scope": {"reference_seeds": [17]}, "subset": {"seed": 20261024},
            "arms": [{"id": f"Q{q}_B{b}_N{n}", "bank_distinct_token_count": n}
                     for n in (32768, 65536, 131072) for q in ("H", "L") for b in ("H", "L")]}


def scalar_rows(plan):
    rows = []
    for ai, arm in enumerate(plan["arms"]):
        for role in ("normal_fit", "normal_threshold"):
            for i, image in enumerate(plan["groups"]["c"][role]):
                v = i + (.25 if role == "normal_threshold" else 0)
                rows.append({"class_name": "c", "reference_seed": 17, "arm_id": arm["id"], "image_id": image,
                             "role": role, "top": .2 + (ai + 1) * v, "max": 1. + (ai + 1) * (v + v*v/100)})
    return rows


class MatcherTests(unittest.TestCase):
    def test_nested_oracle_strata_and_chunking(self):
        parent, query = unit_rows(32, 7, 1), unit_rows(11, 7, 2)
        ids = [run.prep.nested_indices(["r0", "r1"], k, angles=(0, 90), crops=2, side=2) for k in (1, 2, 4)]
        order, sizes = run.nested_order(ids, len(parent))
        self.assertEqual(sizes, [8, 16, 32])
        self.assertEqual(len(set(order.tolist())), 32)
        for qc, bc in ((1, 1), (3, 5), (11, 32)):
            cfg = config(query_chunk=qc, bank_chunk=bc)
            m = run.Matcher(cfg, "cpu", run.Guard(cfg))
            out = m.nested(query, m.upload(parent[order]), sizes)
            for index, n in zip(ids, sizes):
                oracle = np.maximum(0, 1 - (query @ parent[index].T).max(axis=1))
                np.testing.assert_allclose(out[n], oracle, atol=2e-6, rtol=0)
            self.assertTrue(np.all(out[8] >= out[16]))
            self.assertTrue(np.all(out[16] >= out[32]))

    def test_permutation_and_exact_duplicate_nulls(self):
        q, b = unit_rows(9, 5, 3), unit_rows(12, 5, 4)
        c = config()
        m = run.Matcher(c, "cpu", run.Guard(c))
        base = m.nested(q, m.upload(b), [len(b)])[len(b)]
        for other in (b[::-1], np.tile(b, (4, 1))):
            np.testing.assert_allclose(m.nested(q, m.upload(other), [len(other)])[len(other)], base, atol=2e-6, rtol=0)

    def test_real_normal_probe_positions_and_limits(self):
        c = config(query_chunk=64, bank_chunk=16, max_similarity_bytes=64*16*4)
        m = run.Matcher(c, "cpu", run.Guard(c))
        q, b = unit_rows(4096, 7, 31), unit_rows(24, 7, 32)
        result = run.real_null_probe(q, b, m, 16, 2e-6)
        self.assertEqual(result['query_token_indices'], [crop * 1024 + i for crop in range(4) for i in range(16)])
        self.assertEqual(result['storage_rows'], {'original': 24, 'reverse': 24, 'duplicate4': 96})
        self.assertTrue(all(x <= 2e-6 for x in result['max_abs_error'].values()))
        with self.assertRaisesRegex(ValueError, 'contract'):
            run.real_null_probe(q, b, m, 17, 2e-6)

    def test_invalid_features_and_indices(self):
        cfg = config()
        m = run.Matcher(cfg, "cpu", run.Guard(cfg))
        for bad in (np.zeros((3, 4), np.float32), np.full((3, 4), np.nan, np.float32), unit_rows(3, 4, 1).astype(np.float64)):
            with self.assertRaises(ValueError):
                m.upload(bad)
        with self.assertRaises(ValueError):
            run.nested_order([np.array([0, 1]), np.array([1, 2, 3])], 4)
        with self.assertRaises(ValueError):
            run.nested_order([np.array([0, 0])], 2)
        with self.assertRaises(ValueError):
            run.nested_order([np.array([3])], 2)

    def test_resource_guards(self):
        with self.assertRaises(ValueError):
            run.Matcher(config(max_similarity_bytes=1), "cpu", run.Guard(config()))
        with patch.object(run.time, "monotonic", side_effect=[0., 2.]):
            guard = run.Guard(config(max_wall_seconds=1))
            with self.assertRaises(TimeoutError):
                guard.check()


class ReadoutTests(unittest.TestCase):
    def test_top2007_and_max(self):
        rendered = np.arange(448 * 448, dtype=np.float32).reshape(448, 448) / 100000
        _, result = run.map_readout(np.ones((4, 32, 32), np.float32), (1000, 700), np.ones((32, 32), bool), lambda *args: rendered)
        self.assertAlmostEqual(result["top"], float(np.sort(rendered.astype(np.float64).ravel())[-2007:].mean()))
        self.assertEqual(result["max"], float(rendered.max()))
        with self.assertRaises(ValueError):
            run.map_readout(np.ones((4, 32, 32), np.float32), (1000, 700), np.full((32, 32), 2), lambda *a: rendered)
        with self.assertRaises(ValueError):
            run.map_readout(np.ones((4, 32, 32), np.float32), (1000, 700), np.ones((32, 32)), lambda *a: rendered * np.nan)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV absent locally; run on CPU environment with frozen dependencies")
    def test_real_frozen_stitch_constants(self):
        plan = {"source_binding_sha256": {"pilot_core.py": run.prep.sha(run.prep.SOURCE / "pilot_core.py")}}
        stitch = run.load_stitch(plan)
        for wh in ((1500, 1000), (1001, 1499), (448, 448)):
            rendered, values = run.map_readout(np.ones((4, 32, 32), np.float32), wh, np.ones((32, 32), bool), stitch)
            np.testing.assert_allclose(rendered, 1., atol=1e-7, rtol=0)
            self.assertEqual(values, {"top": 1., "max": 1.})
            rendered, _ = run.map_readout(np.ones((4, 32, 32), np.float32), wh, np.zeros((32, 32), bool), stitch)
            self.assertFalse(rendered.any())

    def test_calibration_exact_oracle_and_order(self):
        plan = small_plan()
        rows = scalar_rows(plan)
        parameters, scores = run.calibrate(rows, plan)
        shuffled = list(reversed(rows))
        p2, s2 = run.calibrate(shuffled, plan)
        self.assertEqual(parameters, p2)
        self.assertEqual(scores, s2)
        self.assertEqual(len(parameters), 12)
        for p in parameters:
            got = [r for r in scores if r["arm_id"] == p["arm_id"] and r["role"] == "normal_threshold"]
            self.assertEqual(p["threshold"], sorted(r["score"] for r in got)[48])
            self.assertEqual(sum(r["alarm"] for r in got), 1)
            self.assertFalse(next(r for r in got if r["score"] == p["threshold"])["alarm"])
        for bad in (np.ones(50), np.full(50, np.nan), np.arange(49)):
            with self.assertRaises(ValueError):
                run.fit50(bad)
        with self.assertRaises(ValueError):
            run.calibrate(rows[:-1], plan)
        with self.assertRaises(ValueError):
            run.calibrate(rows + [rows[0]], plan)
        wrong = [dict(r) for r in rows]
        wrong[0]["role"] = "test"
        with self.assertRaises(ValueError):
            run.calibrate(wrong, plan)

    def test_interaction_and_capacity(self):
        plan = small_plan()
        _, scores = run.calibrate(scalar_rows(plan), plan)
        effects, summaries = run.normal_contrasts(scores, [32768, 65536, 131072])
        self.assertEqual(len(effects), 100 * 23)
        lookup = {r["arm_id"]: r for r in scores if r["image_id"] == "f10"}
        row = next(x for x in effects if x["image_id"] == "f10" and x["contrast"] == "QxB_N32768")
        for field in ("top", "max", "score"):
            self.assertAlmostEqual(row[field], lookup['QH_BH_N32768'][field] - lookup['QH_BL_N32768'][field] - lookup['QL_BH_N32768'][field] + lookup['QL_BL_N32768'][field])
        self.assertTrue(all(x["n_images"] == 50 and x["not_independent_test_effect"] for x in summaries))


class FakeBundle:
    def __init__(self, plan):
        self.entries = {image: {"class_name": "c", "role": role, "native_wh": [448, 448]}
                        for role in ("normal_fit", "normal_threshold") for image in plan['groups']['c'][role]}

    def array(self, image, branch):
        if branch == "keep":
            return np.ones((32, 32), bool)
        value = int(image[1:]) + (0 if image[0] == "f" else .25) + (0 if branch == "H" else .5)
        return np.broadcast_to(np.array(value, np.float32), (4, 32, 32, 384))


class FakeMatcher:
    def upload(self, array):
        return array

    def nested(self, query, bank, sizes):
        return {n: np.full(4096, query[0, 0] + float(bank[0, 0]) - n/1e6, np.float32) for n in sizes}


class ControlFlowTests(unittest.TestCase):
    def test_full_12arm_loop_synthetic_sufficient_stats(self):
        plan = small_plan()
        bundle = FakeBundle(plan)
        def bank(*args):
            return np.array([[.2 if args[2] == "H" else .4]], np.float32), args[3]
        def readout(distance, *args):
            v = float(distance[0, 0, 0])
            return np.asarray([v], np.float32), {"top": v, "max": v + .1}
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "bank_for", side_effect=bank), patch.object(run, "map_readout", side_effect=readout):
            result = run.run_matrix(bundle, plan, config(), FakeMatcher(), None, Path(tmp))
            self.assertEqual(result['scalar_rows'], 1200)
            self.assertEqual(result['calibration_groups'], 12)
            self.assertFalse(result['generalization_metrics_computed'])
            scores = json.loads((Path(tmp)/'normal_scores.json').read_text())
            self.assertEqual(len({(x['image_id'], x['arm_id']) for x in scores}), 1200)

    def test_full_map_parity_detects_spatial_swap_with_same_scalar(self):
        plan = small_plan()
        plan['source_binding_sha256'] = {}
        bundle = FakeBundle(plan)
        old = np.linspace(0, 1, 448*448, dtype=np.float32).reshape(448, 448)
        swapped = old[::-1].copy()
        self.assertEqual(float(old.max()), float(swapped.max()))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            np.save(tmp/'normal.npy', old)
            records = [{"class_name": "c", "reference_seed": 17, "image_id": image, "branch": b,
                        "map": {"path": "normal.npy", "sha256": run.prep.sha(tmp/'normal.npy')}}
                       for image in ('f0', 't0') for b in ('H', 'L')]
            descriptor = {'normal_only': True, 'readout_id': run.READOUT_ID, 'source_binding_sha256': {}, 'records': records}
            run.write_json(tmp/'historical.json', descriptor)
            execution = {**config(), 'historical_normal_descriptor': {'path': 'historical.json', 'sha256': run.prep.sha(tmp/'historical.json')},
                         'max_parity_records': 4, 'parity_tolerance': {'map_abs': 2e-5, 'top_abs': 2e-5, 'max_abs': 2e-5, 'rtol': 0},
                         'null_probe_tokens_per_crop': 16, 'null_probe_abs_tolerance': 2e-6}
            fake_bank = lambda *args: (np.array([[.2]], np.float32), [32768, 131072])
            with patch.object(run, 'bank_for', side_effect=fake_bank), patch.object(run, 'real_null_probe', return_value={'max_abs_error': {'reverse': 0., 'duplicate4': 0.}}):
                with patch.object(run, 'map_readout', return_value=(swapped, {'top': float(np.sort(swapped.ravel())[-2007:].astype(np.float64).mean()), 'max': float(swapped.max())})):
                    with self.assertRaisesRegex(ValueError, 'MAP_PARITY_FAILED'):
                        run.parity(bundle, plan, execution, FakeMatcher(), None, tmp, tmp)
                with patch.object(run, 'map_readout', return_value=(old, {'top': float(np.sort(old.ravel())[-2007:].astype(np.float64).mean()), 'max': float(old.max())})):
                    result = run.parity(bundle, plan, execution, FakeMatcher(), None, tmp, tmp)
                    self.assertEqual(result['status'], 'PARITY_PASS')
                    self.assertEqual(result['records'], 4)
                    self.assertEqual(result['real_null_groups'], 2)
                    self.assertTrue(result['real_null_pass'])

    def test_helper_hash_gate_before_any_matcher_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run.write_json(tmp/'plan.json', {'preparation_script_sha256': 'wrong'})
            run.write_json(tmp/'bundle.json', {})
            execution = {**config(), 'version': 'crop-feature-run-execution-v1', 'authorized': True,
                         'stage': 'parity', 'device': 'cpu', 'runner_source_sha256': run.prep.sha(run.__file__),
                         'plan_sha256': run.prep.sha(tmp/'plan.json'), 'bundle_sha256': run.prep.sha(tmp/'bundle.json')}
            run.write_json(tmp/'execution.json', execution)
            args = argparse.Namespace(stage='parity', output=tmp/'out', execution=tmp/'execution.json', device='cpu',
                                      plan=tmp/'plan.json', bundle=tmp/'bundle.json')
            with patch.object(run, 'Matcher') as matcher, self.assertRaisesRegex(ValueError, 'helper source seal'):
                run.execute(args)
            matcher.assert_not_called()

    def test_nested_lineage_mismatch_rejected(self):
        bundle = argparse.Namespace(data={'lineage': {'origin_kind': 'other'}})
        with self.assertRaisesRegex(ValueError, 'export/bundle lineage mismatch'):
            run.verify_export_lineage({'lineage': {'origin_kind': 'new'}}, bundle, {}, {})

    def test_failure_receipt_device_binding_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run.write_json(tmp/'execution.json', {'version': 'crop-feature-run-execution-v1', 'authorized': True, 'stage': 'parity', 'device': 'GPU-not-cpu'})
            args = argparse.Namespace(stage='parity', output=tmp/'out', execution=tmp/'execution.json', device='cpu', plan=tmp/'missing', bundle=tmp/'missing')
            with self.assertRaisesRegex(ValueError, 'CLI device'):
                run.execute(args)
            failure = json.loads((tmp/'out'/'failure.json').read_text())
            self.assertEqual(failure['status'], 'FAILED')
            self.assertFalse(failure['auto_resume'])
            with self.assertRaises(FileExistsError):
                run.execute(args)


if __name__ == '__main__':
    unittest.main()
