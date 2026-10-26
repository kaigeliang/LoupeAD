"""Build pixel-controlled context x local-edit probes; never load an encoder.

Usage: python prepare_locality_inputs.py --selection ... --raw-root ...
       --recipe ... --output NEW_DIRECTORY
Requires numpy and Pillow. PNGs remain outside Git; receipt binds every byte.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version


def sha(data):
    return hashlib.sha256(data).hexdigest()


def box(center, radius, patch):
    r, c = center
    return (slice((r-radius)*patch, (r+radius+1)*patch),
            slice((c-radius)*patch, (c+radius+1)*patch))


def prepare(selection_path, raw_root, recipe_path, output):
    recipe = json.loads(recipe_path.read_text())
    assert (recipe['side'], recipe['patch'], recipe['center_rc'], recipe['guard_radii']) == (448, 14, [16, 16], [4, 8])
    assert recipe['contexts'] == ['original', 'swap_r4', 'dim_r4', 'swap_r8', 'dim_r8']
    assert recipe['local_edits'] == ['none', 'stripe', 'checker']
    assert recipe['identity_sham_count_per_source'] == 1
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    assert sha(selection_bytes) == recipe['selection_sha256']
    donors = selection['donors']
    assert len(donors) == 50 and len({d['image_id'] for d in donors}) == 50
    assert all(d['role'] == 'normal_fit' and d['class_name'] == 'candle'
               and d['condition'] == 'clean' for d in donors)
    ranked = sorted(donors, key=lambda d: sha((recipe['salt']+'|'+d['image_id']).encode()))
    n = recipe['source_count']
    sources, context_donors = ranked[:n], ranked[n:2*n]
    assert len(context_donors) == n
    assert not output.exists(), 'Refuse to overwrite an existing evidence directory'
    output.mkdir(parents=True)
    side, patch = recipe['side'], recipe['patch']
    center = recipe['center_rc']
    inner = box(center, 0, patch)
    protected = box(center, min(recipe['guard_radii']), patch)
    inputs, rows = [], []

    def read_view(item):
        file = raw_root / item['image_id']
        data = file.read_bytes()
        assert sha(data) == item['source_image_file_sha256'], file
        with Image.open(file) as im:
            im = im.convert('RGB')
            assert list(im.size) == item['native_wh']
            w, h = im.size
            cw, ch = round(4*w/7), round(4*h/7)
            # Fixed top-left H view: no post-intervention resizing.
            view = np.asarray(im.crop((0, 0, cw, ch)).resize(
                (side, side), Image.Resampling.BILINEAR)).copy()
        inputs.append({'image_id': item['image_id'], 'role': item['role'],
                       'file_sha256': sha(data), 'native_wh': item['native_wh'],
                       'native_box_half_open': [0, 0, cw, ch],
                       'view_rgb_sha256': sha(view.tobytes())})
        return view

    previews = []
    for idx, (source, donor) in enumerate(zip(sources, context_donors)):
        original, donor_view = read_view(source), read_view(donor)
        contexts = {'original': original.copy()}
        for radius in recipe['guard_radii']:
            guard = box(center, radius, patch)
            for family in ('swap', 'dim'):
                edited = (donor_view.copy() if family == 'swap' else
                          np.floor(original.astype(np.float64)*recipe['dim_factor']).astype(np.uint8))
                edited[guard] = original[guard]
                assert np.array_equal(edited[protected], original[protected])
                contexts[f'{family}_r{radius}'] = edited
        patches = {'none': original[inner].copy()}
        stripe = original[inner].astype(np.int16)
        c = patch//2
        stripe[:, c-1:c+1] -= recipe['stripe_delta']
        patches['stripe'] = np.clip(stripe, 0, 255).astype(np.uint8)
        yy, xx = np.indices((patch, patch))
        sign = (((yy+xx) % 2)*2-1)[..., None]
        patches['checker'] = np.clip(original[inner].astype(np.int16) +
                                     sign*recipe['checker_delta'], 0, 255).astype(np.uint8)
        assert all(np.any(p != patches['none']) for k, p in patches.items() if k != 'none')
        variants = {(ctx, loc): array.copy() for ctx, array in contexts.items() for loc in patches}
        for (ctx, loc), array in variants.items():
            array[inner] = patches[loc]
        # Identity insertion follows the same swap+restore route, using itself as donor.
        sham = original.copy()
        sham[protected] = original[protected]
        variants[('sham', 'none')] = sham
        assert np.array_equal(sham, original)
        for (ctx, loc), array in variants.items():
            expected = variants[('original', loc)]
            assert np.array_equal(array[protected], expected[protected])
            if loc != 'none':
                mask = np.ones((side, side), dtype=bool)
                mask[inner] = False
                assert np.array_equal(array[mask], contexts[ctx][mask])
            delta = np.abs(array.astype(np.int16)-original.astype(np.int16))
            rel = f'png/S{idx+1:02d}_{ctx}_{loc}.png'
            file = output / rel
            file.parent.mkdir(exist_ok=True)
            Image.fromarray(array).save(file)
            # Decode saved bytes as well as checking the in-memory arrays.
            with Image.open(file) as im:
                assert np.array_equal(np.asarray(im), array)
            rows.append({'source_index': idx+1, 'source_image_id': source['image_id'],
                         'context_donor_id': donor['image_id'], 'context': ctx, 'local_edit': loc,
                         'path': rel, 'png_sha256': sha(file.read_bytes()),
                         'rgb_sha256': sha(array.tobytes()),
                         'protected_rgb_sha256': sha(array[protected].tobytes()),
                         'center_rgb_sha256': sha(array[inner].tobytes()),
                         'changed_pixel_count': int(np.any(delta != 0, axis=2).sum()),
                         'pixel_l1_sum': int(delta.sum()),
                         'protected_region_matches_same_local_edit': True})
        if idx < 2:
            previews.append([variants[k] for k in [('original','none'),('swap_r4','none'),
                                                   ('original','stripe'),('swap_r4','stripe')]])
    receipt = {'schema': 'locality-inputs-v1', 'status': 'INPUTS_VERIFIED_ENCODER_NOT_RUN',
               'recipe_sha256': sha(recipe_path.read_bytes()), 'selection_sha256': sha(selection_bytes),
               'script_sha256': sha(Path(__file__).read_bytes()), 'pillow_version': pillow_version,
               'numpy_version': np.__version__, 'normal_sources': n, 'normal_context_donors': n,
               'input_count': len(inputs), 'variant_count': len(rows),
               'model_forwards': 0, 'training_updates': 0, 'gpu_seconds': 0,
               'test_rgb_or_mask_read': False, 'normal_split_independently_reaudited': False,
               'limits': ['candle fit inputs only; not representative performance evidence',
                          'local synthetic edits are sensitivity probes, not real defects',
                          'identity sham checks implementation, not splice OOD',
                          'two guard sizes confound seam distance with edited area',
                          'source role inherited from sealed selection; no new split audit',
                          'no original H feature or H-view hash parity claimed'],
               'inputs': inputs, 'variants': rows}
    assert len(rows) == recipe['intended_output_count'] == n*16
    (output/'input_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    canvas = Image.new('RGB', (920, 590), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), 'INPUT DESIGN ONLY - no model results. Same center pixels within each row-pair.', fill='black')
    labels = ['Original', 'Remote context changed', 'Local stripe', 'Remote + local stripe']
    for row_id, row in enumerate(previews):
        for col, array in enumerate(row):
            x, y = 8+col*230, 44+row_id*270
            draw.text((x,y), labels[col], fill='black')
            im = Image.fromarray(array).resize((224,224))
            mark = ImageDraw.Draw(im)
            mark.rectangle((112,112,118,118), outline='#ff00cc', width=1)
            canvas.paste(im,(x,y+22))
    canvas.save(output/'input_preview.png')
    print(json.dumps({k:receipt[k] for k in ['status','normal_sources','normal_context_donors',
                                           'variant_count','model_forwards','gpu_seconds']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', required=True, type=Path)
    p.add_argument('--raw-root', required=True, type=Path)
    p.add_argument('--recipe', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    prepare(a.selection, a.raw_root, a.recipe, a.output)
