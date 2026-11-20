"""Assert original-byte thumbnail parity and actual paired crop inputs."""
import hashlib
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from hiad.utils.split_and_gather import MultiResolutionHRImageSpliter

from hiad_crop_detail import crop_sample


def audit():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / 'course_runtime/course_manifest.json').read_text())
    boxes = MultiResolutionHRImageSpliter(2048, 512, [0, 1], None)
    records = []
    for category, cls in manifest['classes'].items():
        cell = cls['seeds']['0']['8']
        examples = (('reference', cell['references'][0]), ('calibration', cell['calibration'][0]), ('test', cls['test'][0]))
        for role, image_id in examples:
            path = str(root / 'data' / image_id)
            labels = {'label': 0, 'label_name': 'good'} if role == 'reference' else {}
            high = crop_sample(path, clsname=category, **labels)
            low = pickle.loads(pickle.dumps(crop_sample(path, 'low', clsname=category, **labels)))
            for sample in (high, low):
                assert sample.get_image_path() == path
                assert sample.clsname == category and sample.label == labels.get('label')
                sample.open()
            high_thumb = high.down_sampling_to_LR(512).image
            low_thumb = low.down_sampling_to_LR(512).image
            assert np.array_equal(high_thumb, low_thumb), (category, role, 'thumbnail')
            expected = np.array(Image.fromarray(high_thumb).resize((2048, 2048), Image.Resampling.BILINEAR))
            crop_changes = context_changes = 0
            for box in boxes:
                h_patch = high[box.main_index]
                l_patch = low[box.main_index]
                assert h_patch.main_index == l_patch.main_index == box.main_index
                ix = box.main_index
                assert np.array_equal(l_patch.image, expected[ix.y:ix.y+ix.height, ix.x:ix.x+ix.width])
                crop_changes += not np.array_equal(h_patch.image, l_patch.image)
                for ix in box.low_resolution_indexes:
                    h_patch.add_low_resolution_images(ix, high.image)
                    l_patch.add_low_resolution_images(ix, low.image)
                    context = expected[ix.y:ix.y+ix.height, ix.x:ix.x+ix.width]
                    assert np.array_equal(l_patch.low_resolution_images[-1], cv2.resize(context, (512, 512)))
                    context_changes += not np.array_equal(h_patch.low_resolution_images[-1], l_patch.low_resolution_images[-1])
                assert h_patch.low_resolution_indexes == l_patch.low_resolution_indexes
            assert crop_changes and context_changes, (category, role)
            records.append({'role': role, 'id': image_id, 'thumbnail_sha256': hashlib.sha256(high_thumb.tobytes()).hexdigest(),
                            'changed_primary_crops': crop_changes, 'changed_context_crops': context_changes})
            high.close()
            low.close()
    return {'status': 'PASS', 'audit': 'crop input and original thumbnail parity, not a metric result', 'images': records}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
