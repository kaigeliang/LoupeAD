"""CPU-only runner entry guards; no constructor, checkpoint, GPU or data reads."""
import copy
import importlib
import json
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
run = importlib.import_module('scripts.context_mixture.run')
import torch


class RunnerGuardTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((ROOT/'research/outputs/context_mixture_pilot_v1/contract.json').read_text())

    def test_exact_stage_a_identity_budget(self):
        run.assert_stage_a(self.contract)
        for kind in ('stage', 'scope', 'budget'):
            c = copy.deepcopy(self.contract)
            if kind == 'stage':
                c['stage'] = 'transfer_after_gate'
            elif kind == 'scope':
                c['scope'][0]['test'][0] = 'unapproved.png'
            else:
                c['budget']['full_dino_views'] = 32000
            with self.assertRaises(AssertionError):
                run.assert_stage_a(c)

    def test_unknown_image_rejected_before_path_read(self):
        r = object.__new__(run.Run)
        r.allowed = {}
        with patch.object(run, 'data_path', side_effect=AssertionError('Data access forbidden')):
            with self.assertRaises(KeyError):
                r.rgb('visa', 'macaroni2/stageB.png')

    def test_encoder_cap_before_device_or_forward(self):
        r = object.__new__(run.Run)
        r.c = self.contract
        r.views = self.contract['budget']['full_dino_views']
        r.check = lambda: None
        with patch.object(torch.Tensor, 'to', side_effect=AssertionError('Device touched')):
            with self.assertRaisesRegex(RuntimeError, 'Forward cap'):
                r.encode(torch.zeros(3, 14, 14))

    def test_failed_encoder_attempt_still_counted_without_gpu(self):
        r = object.__new__(run.Run)
        r.c, r.views = self.contract, 0
        r.check = lambda: None
        def fail(_):
            raise RuntimeError('Synthetic encoder failure')
        r.model = types.SimpleNamespace(model=types.SimpleNamespace(forward_features=fail))
        # No device movement: synthetic callable raises before any tensor ops.
        with patch.object(torch.Tensor, 'to', lambda self, *args, **kwargs: self):
            with self.assertRaisesRegex(RuntimeError, 'Synthetic encoder failure'):
                r.encode(torch.zeros(3, 14, 14))
        self.assertEqual(r.views, 1)

    def test_expired_clock_stops_before_cuda_query(self):
        r = object.__new__(run.Run)
        r.c = self.contract
        r.start = time.monotonic() - 7201
        with patch.object(torch.cuda, 'is_initialized', side_effect=AssertionError('CUDA queried')):
            with self.assertRaisesRegex(RuntimeError, 'wall-clock'):
                r.check()


if __name__ == '__main__':
    unittest.main(verbosity=2)
