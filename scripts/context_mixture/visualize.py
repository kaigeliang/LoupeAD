"""Post-seal diagnostic atlas; display scaling never changes numerical scores."""
import argparse
from pathlib import Path
import json
import hashlib
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.context_mixture import evaluate as ev


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def heat(rgb, m, vmax=None):
    vmax = max(1e-20, float(np.quantile(m, .999))) if vmax is None else max(1e-20, vmax)
    color = cv2.cvtColor(cv2.applyColorMap((np.clip(m/vmax, 0, 1)*255).astype(np.uint8),
                                         cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return (.5*rgb+.5*color).astype(np.uint8), vmax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    receipt = ev.read(out/'evaluation_seal.json')
    assert receipt['status'] == 'EVALUATION_COMPLETE'
    for n, h in receipt['files'].items():
        assert sha(out/n) == h
    contract = ev.read(out/'contract.json')
    assert contract['stage'] == 'development_replay'
    maps = {ev.record_key(r): r for r in ev.read(out/'maps.json')}
    rows = {(r['dataset'], r['class_name'], r['image'], r['arm']): r for r in ev.read(out/'image_evaluation.json')}
    changes = ev.read(out/'paired_changes.json')
    chosen = sorted({ev.record_key(r) for r in changes if r['comparator'] in ['AD_official', 'CropFusion_K', 'LoFusion_K'] or r['event'] == 'rescued'})
    assets = {(s['dataset'], s['class_name'], im): s['expected_assets'][im] for s in contract['scope'] for im in s['test']}
    folder = out/'visuals'
    folder.mkdir(exist_ok=False)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 12)
    except OSError:
        font = ImageFont.load_default()
    pages, entries = [], []
    page = None
    for number, key in enumerate(chosen):
        if time.time() > receipt['workflow_deadline_unix']:
            raise RuntimeError('Original workflow deadline, no extension for rendering')
        if number % 4 == 0:
            page = Image.new('RGB', (1620, 1010), 'white')
            ImageDraw.Draw(page).text((8, 4), 'Stage A changed cases | display p99.9 only; all metrics use unscaled scores | R/C share main color scale', fill='black', font=font)
        ds, cl, image = key
        asset, entry = assets[key], maps[key]
        rgb = cv2.cvtColor(cv2.imread(str(ev.data_path(ds, image))), cv2.COLOR_BGR2RGB)
        gt = ev.load_gt(ds, asset)
        mainmap, extra = ev.load_map(out, entry, 'ContextMixture', asset)
        r, c, _ = extra
        vmax = max(1e-20, float(np.quantile(mainmap, .999)))
        y, x = np.unravel_index(np.argmax(mainmap), mainmap.shape)
        shown = rgb.copy()
        contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown, contours, -1, (0, 255, 60), 2)
        cv2.circle(shown, (int(x), int(y)), max(3, round(min(rgb.shape[:2])*.004)), (255, 50, 50), 3)
        panels = [(shown, 'RGB: greenGT/redMpeak'), (np.repeat((gt*255).astype(np.uint8)[..., None], 3, axis=2), 'GT')]
        for value, name in [(mainmap, 'Main M'), (r, 'Residual R'), (c, 'KL C')]:
            h, _ = heat(rgb, value, vmax)
            panels.append((h, name))
        for arm, name in [('AD_official', 'AD official'), ('CropFusion_K', 'Hi crop'), ('LoFusion_K', 'Lo crop')]:
            m, _ = ev.load_map(out, entry, arm, asset)
            h, _ = heat(rgb, m)
            panels.append((h, name))
        side = max(48, round(min(rgb.shape[:2])*.18))
        y0, y1 = max(0, y-side//2), min(len(rgb), y+side//2)
        x0, x1 = max(0, x-side//2), min(rgb.shape[1], x+side//2)
        focus = rgb[y0:y1, x0:x1].copy()
        panels.append((focus, f'M peak RGB ({x},{y})'))
        base_y = 28+(number % 4)*244
        draw = ImageDraw.Draw(page)
        changed = [z for z in changes if ev.record_key(z) == key and (z['comparator'] in ['AD_official', 'CropFusion_K', 'LoFusion_K'] or z['event'] == 'rescued')]
        header = f'{ds}/{cl}/{Path(image).name} label={asset["label"]} '+', '.join(z['event']+' vs '+z['comparator'] for z in changed)
        draw.text((5, base_y), header, fill='black', font=font)
        for col, (pic, label) in enumerate(panels):
            tile = Image.fromarray(pic)
            tile.thumbnail((176, 176), Image.Resampling.LANCZOS)
            page.paste(tile, (180*col+2, base_y+22))
            draw.text((180*col+2, base_y+202), label, fill='black', font=font)
            if col in [2, 5, 6, 7]:
                arm = {2:'ContextMixture', 5:'AD_official', 6:'CropFusion_K', 7:'LoFusion_K'}[col]
                row = rows[(*key, arm)]
                draw.text((180*col+2, base_y+219), f'{row["score"]:.4g} / {row["threshold"]:.4g}', fill='black', font=font)
        entries.append(dict(dataset=ds, class_name=cl, image=image, label=asset['label'],
                            events=[{'event': z['event'], 'comparator': z['comparator']} for z in changed],
                            page=f'page_{number//4:03d}.jpg', row=number % 4, main_peak_xy=[int(x),int(y)],
                            main_focus_box=[int(v) for v in (x0,y0,x1,y1)], manual_background_label='NOT_REVIEWED'))
        if number % 4 == 3 or number == len(chosen)-1:
            path = folder/f'page_{number//4:03d}.jpg'
            page.save(path, quality=92)
            pages.append(dict(path=str(path.relative_to(out)), sha256=sha(path)))
    ev.save(folder/'manifest.json', dict(status='ATLAS_GENERATED_NOT_HUMAN_GROUND_TRUTH', entries=entries,
              pages=pages, source_sha256=sha(__file__), count=len(entries),
              caveat='No-GT hotspot is not automatically background. Requires visual attribution; normal images included.'))
    print('ATLAS', len(chosen), 'cases', len(pages), 'pages', flush=True)


if __name__ == '__main__':
    main()
