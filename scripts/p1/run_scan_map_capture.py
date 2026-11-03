"""Capture all fixed train-fit, calibration and development patch maps before readout analysis."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ARMS = ('global_1nn',)
PROTOCOL = ROOT / 'research/outputs/scan_readout_screen_v1/protocol.json'


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--execute-gpu', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['status'] != 'FROZEN_READY_TO_RUN' or protocol['runner_sha256'] != sha256(__file__):
        raise SystemExit('PROTOCOL_OR_RUNNER_MISMATCH')
    for name, expected in protocol['input_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise SystemExit(f'INPUT_HASH_MISMATCH:{name}')
    verify_transferred_pins()
    selection = verify_selection()
    fit=json.loads((ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json').read_text())
    from PIL import Image
    import numpy as np
    for cls,items in fit['classes'].items():
        if len(items)!=32: raise ValueError('NORMAL_FIT_COUNT')
        for item in items:
            path=ROOT/'data/visa_p1/raw'/item['image']
            if sha256(path)!=item['sha256']: raise ValueError('NORMAL_FIT_BYTES_MISMATCH')
            with Image.open(path) as im: a=np.asarray(im.convert('RGB'))
            shape='x'.join(map(str,a.shape)).encode()+b'|'
            if hashlib.sha256(shape+a.tobytes()).hexdigest()!=item['decoded_sha256']: raise ValueError('NORMAL_FIT_DECODE_MISMATCH')
    config = json.loads(CONFIG.read_text())
    if args.preflight:
        print(json.dumps({'status': 'PASS', 'forwards': 0, 'samples': len(selection['samples']),
                          'protocol_sha256': sha256(PROTOCOL)}, indent=2))
        return
    if not args.output or ROOT / 'runs' not in args.output.resolve().parents or args.output.exists():
        raise SystemExit('A NEW output directory below runs/ is required')
    output = args.output.resolve()
    output.mkdir(parents=True)
    os.environ['XFORMERS_DISABLED'] = '1'
    import cv2
    import faiss
    import numpy as np
    import torch
    from PIL import Image
    from trace_core import normalize_features, nearest, official_image_score, geometry, query_mask_occupancy
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_REQUIRED')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(4)
    start = time.monotonic()
    count = 0
    scores, parity, map_files = [], [], []
    model = load_frozen_model('cuda:0', config)
    from src.utils import rotate_image
    save_json(output / 'run_config.json', {'protocol_sha256': sha256(PROTOCOL),
              'selection_sha256': sha256(OUT / 'selection_manifest.json'), 'config': config,
              'gpu_name': torch.cuda.get_device_name(0), 'training_updates': 0})

    def extract(path, angle):
        nonlocal count
        if count >= protocol['max_forwards'] or time.monotonic() - start > protocol['wall_seconds_cap']:
            raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr = cv2.imread(str(ROOT / 'data/visa_p1/raw' / path))
        if bgr is None:
            raise ValueError(f'IMAGE_READ_FAIL:{path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = rotate_image(rgb, angle) if angle else rgb
        tensor, grid = model.prepare_image(image)
        resized = model.transform.transforms[0](Image.fromarray(image))
        feat = model.extract_features(tensor)
        count += 1
        return feat, geometry((rgb.shape[1], rgb.shape[0]), (resized.height, resized.width), grid, angle)

    def build_gpu_bank(bank):
        cpu = np.ascontiguousarray(bank, dtype=np.float32)
        gpu = torch.from_numpy(cpu).to('cuda:0')
        return cpu, gpu, torch.sum(gpu * gpu, dim=1)

    try:
        for cls in config['classes']:
            spec = selection['classes'][cls]
            refs = sorted({p for choices in spec['references'].values() for p in choices['4']})
            cache = {(ref, a): extract(ref, a)[0] for ref in refs for a in ANGLES}
            banks = {}
            for seed in config['reference_seeds']:
                refset = spec['references'][str(seed)]['4']
                if len(refset) != 4 or len(set(refset)) != 4:
                    raise ValueError('REQUIRES_FOUR_DISTINCT_REFERENCE_FILES')
                full=normalize_features(np.concatenate([cache[(ref,a)] for ref in refset for a in ANGLES]))
                banks[seed]=build_gpu_bank(full)
            queries = spec['queries']['normal'] + spec['queries']['anomaly']
            fit_paths=[x['image'] for x in fit['classes'][cls]]
            for pos, path in enumerate(queries + spec['calibration'] + fit_paths):
                feat, geo = extract(path, 0)
                np.random.seed(config['pca_random_state'])
                keep = model.compute_background_mask(feat, tuple(geo['grid_hw']), threshold=10, masking_type=True)
                query = normalize_features(feat)
                qt = torch.from_numpy(query).to('cuda:0')
                qn = torch.sum(qt * qt, dim=1, keepdim=True)
                token = hashlib.sha256(path.encode()).hexdigest()[:16]
                role = 'normal_fit' if path in fit_paths else ('calibration' if path in spec['calibration'] else 'development_query')
                for seed in config['reference_seeds']:
                    cpu,gpu,norms=banks[seed];d,idx=nearest_gpu(gpu,norms,qt,qn,torch)
                    if pos==0:
                        ref_d,ref_idx=nearest(cpu,query);err=float(np.max(np.abs(ref_d-d)))
                        parity.append({'class':cls,'seed':seed,'max_abs':err,'index_disagreements':int(np.sum(ref_idx!=idx))})
                        if err>protocol['distance_parity_abs_tolerance']:raise ValueError('FAISS_PARITY_FAIL')
                    scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':'global_1nn','role':role,'score':official_image_score(d,keep)})
                    folder=output/cls/f'seed{seed}'/'k4';folder.mkdir(parents=True,exist_ok=True)
                    map_path=folder/f'{token}.npz'
                    np.savez_compressed(map_path,raw_distance=d,keep_mask=keep,grid_hw=np.asarray(geo['grid_hw']))
                    map_files.append({'class':cls,'seed':seed,'image':path,'role':role,'path':str(map_path.relative_to(output)),'sha256':sha256(map_path)})
                if (pos + 1) % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
        save_json(output/'scores.json',scores);save_json(output/'map_manifest.json',map_files)
        old=json.loads((ROOT/protocol['baseline_scores_path']).read_text())
        key=lambda r:(r['class_name'],r['seed'],r['role'],r['image'],r['k'])
        a={key(r):r['score'] for r in scores if r['role']!='normal_fit'}
        b={key(r):r['score'] for r in old if r['arm']=='global_1nn' and r['k']==4}
        if len(a)!=672 or a.keys()!=b.keys():raise ValueError('BASELINE_IDENTITIES_MISMATCH')
        error=max(abs(a[k]-b[k]) for k in a)
        if error>protocol['baseline_score_abs_tolerance']:raise ValueError('BASELINE_PARITY_FAIL')
        save_json(output/'scoring_seal.json',{'scores_sha256':sha256(output/'scores.json'),'map_manifest_sha256':sha256(output/'map_manifest.json'),
                  'forwards':count,'baseline_score_max_abs':error,'development_gt_mask_files_hashed_during_preflight':True,
                  'development_gt_masks_decoded_or_used_in_scoring':False})
        save_json(output/'parity.json',{'distance_checks':parity})
        save_json(output/'completion.json',{'status':'MAPS_AND_SCORES_SEALED','forward_images':count,'score_rows':len(scores),
                  'map_files':len(map_files),'elapsed_seconds':time.monotonic()-start,'distance_checks':len(parity),'training_updates':0})
    except Exception as exc:
        save_json(output / 'failure.json', {'status': 'FAILED_OR_BUDGET_STOP', 'error': str(exc),
                  'forward_images': count, 'elapsed_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
