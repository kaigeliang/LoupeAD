"""Reuse P1 selection; create model-compatible metadata, no new dataset extraction."""
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.diagnostics.common import ROOT, OUT, check_source_revisions, read_json, save_json, sha256


def main():
    config = check_source_revisions()
    selection = read_json(ROOT / config['selection_manifest'])
    view = ROOT / 'data/visa_three_model'
    view.mkdir(exist_ok=True)
    for cls in config['classes']:
        link = view / cls
        target = ROOT / 'data/visa_p1/raw' / cls
        if not link.is_symlink():
            if link.exists():
                raise ValueError(f'Refuse to replace existing view: {link}')
            link.symlink_to(os.path.relpath(target, view), target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError('Data view target changed')
    roles = {role: {cls: [] for cls in config['classes']}
             for role in ['test', 'calibration', 'reference_union']}
    for sample in selection['samples']:
        role = {'development_query': 'test', 'calibration': 'calibration',
                'reference': 'reference_union'}[sample['role']]
        row = dict(img_path=sample['image'], mask_path=sample.get('mask') or '',
                   cls_name=sample['class_name'], specie_name='',
                   anomaly=int(sample['label'] == 'anomaly'))
        roles[role][sample['class_name']].append(row)
    # No train key: official ReMP random-with-replacement sampler must not be used.
    # Instead choose exact nested reference IDs from the frozen selection.
    save_json(view / 'meta.json', {'test': roles['test']})
    save_json(view / 'calibration_meta.json', {'test': roles['calibration']})
    save_json(view / 'reference_manifest.json', {
        cls: selection['classes'][cls]['references'] for cls in config['classes']})
    images = []
    from PIL import Image
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
    preprocess = Compose([Resize((518, 518), interpolation=InterpolationMode.BICUBIC),
                          CenterCrop((518, 518)), lambda im: im.convert('RGB'), ToTensor(),
                          Normalize((0.48145466, 0.4578275, 0.40821073),
                                    (0.26862954, 0.26130258, 0.27577711))])
    for sample in selection['samples']:
        path = view / sample['image']
        with Image.open(path) as image:
            shape = list(preprocess(image).shape)
            assert shape == [3, 518, 518]
        images.append(dict(id=sample['image'], role=sample['role'], tensor_shape=shape))
    save_json(OUT / 'data_receipt.json', dict(
        selection_path=config['selection_manifest'], selection_sha256=config['selection_sha256'],
        data_view=str(view.relative_to(ROOT)), image_count=len(images),
        development_queries=sum(map(len, roles['test'].values())),
        calibration_normals=sum(map(len, roles['calibration'].values())),
        new_images_extracted=0, confirmation_images_decoded=0,
        geometry='AC/ReMP square-518 bicubic image; GT nearest cells joined after scoring',
        mask_policy='GT masks binary >0; quantitative geometry nearest-neighbor; official bilinear GT reported separately',
        images=images,
        metadata_sha256={str(p.relative_to(ROOT)): sha256(p)
                         for p in view.glob('*.json')}))
    print('Reused 271 images / 96 queries / 128 calibration; no new extraction or encoder')


if __name__ == '__main__':
    main()
