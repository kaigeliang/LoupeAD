"""Single-process inference for the VisA HiAD patchcore O2O protocol."""
import copy
import logging
from pathlib import Path

import numpy as np
import torch
from hiad.detectors import HRPatchCore
from hiad.utils.base import load_tasks, set_seed


class _Detector(HRPatchCore):
    def patchcore_emb(self, samples, detach=True, provide_patch_shapes=False):
        # The upstream implementation transfers each descriptor row separately.
        result = super().patchcore_emb(samples, detach=False, provide_patch_shapes=provide_patch_shapes)
        if not detach:
            return result
        if provide_patch_shapes:
            features, shapes = result
            return features.detach().cpu().numpy(), shapes
        return result.detach().cpu().numpy()


class _Cell:
    def __init__(self, trainer, gpu):
        assert trainer.detector_class is HRPatchCore and trainer.batch_size == 1
        self.root = Path(trainer.checkpoint_root)
        self.tasks = load_tasks(str(self.root / 'tasks.json'))
        patch = copy.deepcopy(trainer.config.patch)
        thumbnail = copy.deepcopy(trainer.config.thumbnail)
        thumbnail.patch_size = thumbnail.pop('thumbnail_size')
        assert patch == thumbnail and patch.patch_size == 512
        # O2O has exactly one non-overlapping 512px tile per position.
        assert [t['name'] for t in self.tasks] == [f'task_{i}' for i in range(16)] + ['thumbnail']
        for i, task in enumerate(self.tasks[:-1]):
            index, = task['indexes']
            box = index.main_index
            assert (box.x, box.y, box.width, box.height) == (i % 4 * 512, i // 4 * 512, 512, 512)
        set_seed(trainer.seed)
        self.detector = _Detector(**patch, device=torch.device('cuda', gpu),
                                  logger=logging.getLogger('hiad_fast'), seed=trainer.seed)

    def run(self, samples):
        inputs = [[] for _ in self.tasks]
        for sample in samples:
            sample.open()
            try:
                for i, task in enumerate(self.tasks[:-1]):
                    index, = task['indexes']
                    patch = sample[index.main_index]
                    for ctx in index.low_resolution_indexes or ():
                        patch.add_low_resolution_images(ctx, sample.image)
                    inputs[i].append(patch)
                inputs[-1].append(sample.down_sampling_to_LR(self.tasks[-1]['thumbnail_size']))
            finally:
                # Fresh, image-only inference samples contain ordinary NumPy arrays.
                # Release them directly. Upstream close() triggers a full Python GC per image.
                assert sample.mask is None and sample.foreground is None
                sample.image.image = None
                if hasattr(sample.image, 'original_thumbnail'):
                    sample.image.original_thumbnail = None

        stitched = np.empty((len(samples), 2048, 2048), dtype=np.float64)
        for task, patches in zip(self.tasks, inputs):
            name = task['name']
            self.detector.load_checkpoint(str(self.root / f'{name}_weight.pkl'))
            dataset = self.detector.create_dataset(patches, training=False, task_name=name)
            loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
            parts = self.detector.inference_step(loader, name)
            assert len(parts) == len(samples)
            if name == 'thumbnail':
                thumbnails = np.stack(parts)
            else:
                box = task['indexes'][0].main_index
                stitched[:, box.y:box.y+512, box.x:box.x+512] = parts
            patches.clear()
        results = self.detector.post_processing(stitched, thumbnails, is_normalize=False, gaussian_filter=True)
        return self.detector.get_image_score(results, batch_size=1), results


def fast_infer(trainer, samples, gpu):
    with torch.cuda.device(gpu):
        if not hasattr(trainer, '_hiad_fast_cell'):
            trainer._hiad_fast_cell = _Cell(trainer, gpu)
        return trainer._hiad_fast_cell.run(samples)
