"""CPU-only image preprocessing/GT geometry audit using the official wrapper, without a model."""
import json
import os
import sys
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection


def main():
    import cv2
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label
    from torchvision import transforms
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))
    from src.backbones import DINOv2Wrapper
    config = json.loads(CONFIG.read_text())
    selection = verify_selection()
    # Bypass __init__/load_model completely; only the official prepare_image method is used.
    wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
    wrapper.model = SimpleNamespace(patch_size=14)
    wrapper.transform = transforms.Compose([
        transforms.Resize(config['smaller_edge'], interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(), transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    records = []
    for sample in selection['samples']:
        path = ROOT / 'data/visa_p1/raw' / sample['image']
        with Image.open(path) as original:
            rgb = original.convert('RGB')
            tensor, grid = wrapper.prepare_image(rgb)
            resized = wrapper.transform.transforms[0](rgb)
            item = dict(image=sample['image'], role=sample['role'], class_name=sample['class_name'],
                        original_wh=list(rgb.size), resized_wh=list(resized.size),
                        cropped_hw=list(tensor.shape[1:]), grid_hw=list(grid),
                        device=str(tensor.device), right_crop_pixels=resized.width-tensor.shape[2],
                        bottom_crop_pixels=resized.height-tensor.shape[1])
            assert tensor.device.type == 'cpu'
            assert tuple(tensor.shape[1:]) == (grid[0]*14, grid[1]*14)
        if sample['mask']:
            with Image.open(ROOT / 'data/visa_p1/raw' / sample['mask']) as image:
                raw = (np.array(image) > 0).astype(np.uint8)
            resized_mask = cv2.resize(raw, tuple(item['resized_wh']), interpolation=cv2.INTER_NEAREST)
            cropped = resized_mask[:grid[0]*14, :grid[1]*14]
            connected, count = label(cropped, np.ones((3, 3)))
            areas = np.bincount(connected.ravel())[1:].tolist()
            item.update(resized_gt_pixels=int(resized_mask.sum()), cropped_gt_pixels=int(cropped.sum()),
                        cropped_gt_components=count, component_areas_resized_pixels=areas,
                        tiny_component_count=sum(a <= 196 for a in areas),
                        all_gt_removed_by_crop=bool(resized_mask.any() and not cropped.any()))
        records.append(item)
    save_json(OUT / 'geometry_audit.json', dict(
        status='CPU_PREPROCESSING_ONLY_NO_MODEL_FORWARD', selection_sha256=sha256(OUT/'selection_manifest.json'),
        images=len(records), model_forward_calls=0, gpu_jobs_started=0,
        total_tiny_development_components=sum(r.get('tiny_component_count', 0) for r in records),
        samples_with_all_gt_removed_by_crop=sum(r.get('all_gt_removed_by_crop', False) for r in records),
        note='GT descriptors computed only after the pre-registered hash selection was frozen; IDs were not revised',
        records=records))
    print(f'CPU preprocessing verified for {len(records)} selected images; learned model forwards=0')


if __name__ == '__main__':
    main()
