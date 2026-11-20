"""Run the frozen course runner with the parity-checked fast inference engine."""
import json
import time
from pathlib import Path

import numpy as np

import hiad_tai_detail_runner as producer
from hiad_fast_inference import fast_infer

official_inference = producer.HRTrainer.inference


def accelerated_inference(self, *, test_samples, gpu_ids, return_results_only, evaluators):
    assert len(gpu_ids) == 1 and return_results_only and evaluators is None
    checkpoint = Path(self.checkpoint_root)
    check_low_bank = (
        checkpoint.parent.parent.name == 'outputs_low_detail'
        and checkpoint.parent.name == 'candle_s0_k1'
        and not hasattr(self, '_hiad_fast_cell')
    )
    start = time.monotonic()
    scores, maps = fast_infer(self, test_samples, gpu_ids[0])
    if check_low_bank:
        fast_batch_sec = time.monotonic() - start
        normals = test_samples[:4]
        start = time.monotonic()
        slow_scores, slow_maps = official_inference(
            self, test_samples=normals, gpu_ids=gpu_ids, return_results_only=True, evaluators=None,
        )
        slow_subset_sec = time.monotonic() - start
        score_delta = float(np.max(np.abs(np.array(slow_scores) - scores[:4])))
        map_delta = float(np.max(np.abs(np.array(slow_maps) - maps[:4])))
        receipt = {'status': 'PASS' if score_delta == map_delta == 0 else 'FAIL',
                   'checkpoint': str(checkpoint.relative_to(checkpoint.parents[2])),
                   'gpu': gpu_ids[0], 'samples': [sample.get_image_path() for sample in normals],
                   'max_abs_score_delta': score_delta, 'max_abs_native_map_delta': map_delta,
                   'fast_full_batch_sec': fast_batch_sec, 'slow_four_sample_sec': slow_subset_sec}
        path = checkpoint.parents[2] / 'logs' / 'hiad-low-trained-inference-parity.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(path)
        print('TAI_HIAD_LOW_BANK_PARITY', receipt['status'], flush=True)
        assert receipt['status'] == 'PASS', receipt
    return scores, maps


if __name__ == '__main__':
    producer.HRTrainer.inference = accelerated_inference
    producer.main()
