"""Render predetermined D040 cases from original maps; never select or score."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(root, selection, output):
    cases = json.loads(selection.read_text())['cases']
    manifest = json.loads((root/'research/outputs/course_p1p2/manifest.json').read_text())
    samples = {r['image']: r for r in manifest['samples']}
    parameters = json.loads((root/'research/outputs/course_p3_readout_v1/parameters.json').read_text())
    output.mkdir(parents=True, exist_ok=True)
    source_hashes, pages, rendered = {}, [], []
    for offset in range(0, len(cases), 5):
        batch = cases[offset:offset+5]
        fig, axes = plt.subplots(len(batch), 3, figsize=(12, 3.25*len(batch)), squeeze=False)
        fig.suptitle('D040 frozen cases | GT: lime | map > original normal threshold: white\n'
                     'Heatmap scale is per-panel for display only; predictions use frozen scores.', fontsize=11)
        page_ids = []
        for row, case in enumerate(batch):
            cid, image, cls = case['configuration'], case['image'], case['class_name']
            key = hashlib.sha256(image.encode()).hexdigest()[:20]
            source = root/'data/visa_course/raw'/image
            source_hashes[str(source.relative_to(root))] = sha(source)
            rgb = np.asarray(Image.open(source).convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
            maskpath = samples[image]['mask']
            mask = np.zeros((448,448), dtype=bool)
            if maskpath:
                mp = root/'data/visa_course/raw'/maskpath
                source_hashes[str(mp.relative_to(root))] = sha(mp)
                mask = np.asarray(Image.open(mp).convert('L').resize((448,448),Image.Resampling.NEAREST)) > 0
            axes[row,0].imshow(rgb)
            if mask.any():
                axes[row,0].contour(mask, levels=[.5], colors=['lime'], linewidths=.8)
            kinds = '; '.join(f"{r['arm']}:{r['change']}" for r in case['selection_sources'])
            axes[row,0].set_title(f"#{offset+row+1} {cid.rsplit('_',1)[-1]} {cls}/{Path(image).name}\n"
                                  f"{'ANOMALY' if case['label'] else 'NORMAL'} | {kinds}", fontsize=7.5)
            for col, (model, expected) in enumerate([('ac_common448',case['ac_map_sha256']),
                                                   (cid,case['map_sha256'])],1):
                path = root/'runs/course_p1p2_v1/predictions'/model/cls/(key+'.npz')
                assert sha(path) == expected
                source_hashes[str(path.relative_to(root))] = expected
                with np.load(path, allow_pickle=False) as z:
                    amap = z['map'].astype(np.float64)
                assert amap.shape == (448,448) and np.isfinite(amap).all()
                tau = parameters[model][cls]['thresholds']['B2']
                axes[row,col].imshow(amap, cmap='magma', vmin=0, vmax=max(float(amap.max()),tau,1e-12))
                support = amap > tau
                if support.any() and not support.all():
                    axes[row,col].contour(support, levels=[.5], colors=['white'], linewidths=.65)
                if mask.any():
                    axes[row,col].contour(mask, levels=[.5], colors=['lime'], linewidths=.8)
                expert = 'AC' if col == 1 else 'AD'
                decision = case['decisions'][expert+'_P']
                axes[row,col].set_title(f"{expert} original map | P decision={decision} | map tau={tau:.4g}\n"
                    f"max GT component coverage={case[expert.lower()+'_original_max_GT_component_coverage']:.3f}", fontsize=8)
            margins = '  '.join(f"{a}: {case['scores'][a]-case['thresholds'][a]:+.3f} ({case['decisions'][a]})"
                                for a in ['AD_P','E_mean','E_max','E_soft'])
            axes[row,1].set_xlabel('Score minus own threshold: '+margins,fontsize=7)
            for ax in axes[row]:
                ax.set_xticks([]); ax.set_yticks([])
            ident = {'case_index':offset+row+1,'configuration':cid,'image':image,'label':case['label']}
            rendered.append(ident); page_ids.append(ident)
        fig.tight_layout(rect=(0,0,1,.96))
        page = output/f'cases_{offset//5+1:02}.png'
        if page.exists():
            raise FileExistsError(page)
        fig.savefig(page,dpi=120); plt.close(fig)
        pages.append({'file':page.name,'sha256':sha(page),'cases':page_ids})
    receipt={'status':'RENDERED_PENDING_ACTUAL_VISUAL_REVIEW','selection_sha256':sha(selection),
             'script_sha256':sha(__file__),'cases_rendered':len(rendered),'pages':pages,
             'source_sha256':source_hashes,'source_maps_modified':False,'new_candidate_scores':0,
             'display_note':'GT nearest-resized for display only. Original-resolution component numbers are from frozen evaluation, not recomputed at display resolution. No score or threshold is changed by per-panel heatmap scaling.'}
    (output/'render_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':receipt['status'],'cases':len(rendered),'pages':len(pages)}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    render(args.root.resolve(),args.selection.resolve(),args.output.resolve())
