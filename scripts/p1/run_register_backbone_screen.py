"""Fixed registered-backbone replacement with shared-mask and native-mask arms."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ARMS = ('global_1nn', 'register_shared_mask', 'register_native_mask')
PROTOCOL = ROOT / 'research/outputs/register_backbone_screen_v1/protocol.json'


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
    if sha256(Path(protocol['register_weight_path'])) != protocol['register_weight_sha256']:
        raise ValueError('REGISTER_WEIGHT_SHA_MISMATCH')
    selection = verify_selection()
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
    scores, parity, mask_checks = [], [], []
    model = load_frozen_model('cuda:0', config)
    from src.utils import rotate_image
    from dinov2.hub.backbones import dinov2_vits14_reg
    import copy
    weights=Path(protocol['register_weight_path'])
    if sha256(weights)!=protocol['register_weight_sha256']: raise ValueError('REGISTER_WEIGHT_SHA_MISMATCH')
    register_net=dinov2_vits14_reg(pretrained=False)
    state=torch.load(weights,map_location='cpu',weights_only=True)
    register_net.load_state_dict(state,strict=True)
    if register_net.num_register_tokens!=4: raise ValueError('REGISTER_COUNT_MISMATCH')
    register_net.eval().requires_grad_(False)
    register=copy.copy(model);register.model=register_net.to('cuda:0')
    old=json.loads((ROOT/protocol['baseline_scores_path']).read_text())
    baseline={(r['class_name'],r['seed'],r['role'],r['image']):r['score'] for r in old if r['arm']=='global_1nn' and r['k']==4}
    if len(baseline)!=672: raise ValueError('BASELINE_ROW_COUNT')
    save_json(output / 'run_config.json', {'protocol_sha256': sha256(PROTOCOL),
              'selection_sha256': sha256(OUT / 'selection_manifest.json'), 'config': config,
              'gpu_name': torch.cuda.get_device_name(0), 'training_updates': 0})

    def extract(path, angle, wrapper):
        nonlocal count
        if count >= protocol['max_forwards'] or time.monotonic() - start > protocol['wall_seconds_cap']:
            raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr = cv2.imread(str(ROOT / 'data/visa_p1/raw' / path))
        if bgr is None:
            raise ValueError(f'IMAGE_READ_FAIL:{path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = rotate_image(rgb, angle) if angle else rgb
        tensor, grid = wrapper.prepare_image(image)
        resized = wrapper.transform.transforms[0](Image.fromarray(image))
        feat = wrapper.extract_features(tensor)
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
            cache = {(ref, a): extract(ref, a, register)[0] for ref in refs for a in ANGLES}
            banks = {}
            for seed in config['reference_seeds']:
                refset = spec['references'][str(seed)]['4']
                if len(refset) != 4 or len(set(refset)) != 4:
                    raise ValueError('REQUIRES_FOUR_DISTINCT_REFERENCE_FILES')
                full=normalize_features(np.concatenate([cache[(ref,a)] for ref in refset for a in ANGLES]))
                banks[seed]=build_gpu_bank(full)
            queries = spec['queries']['normal'] + spec['queries']['anomaly']
            for pos, path in enumerate(queries + spec['calibration']):
                feat, geo = extract(path, 0, model)
                other, rgeo = extract(path, 0, register)
                if rgeo['grid_hw']!=geo['grid_hw'] or other.shape!=feat.shape: raise ValueError('ENCODER_SHAPE_MISMATCH')
                np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feat,tuple(geo['grid_hw']),threshold=10,masking_type=True)
                np.random.seed(config['pca_random_state'])
                native=register.compute_background_mask(other,tuple(geo['grid_hw']),threshold=10,masking_type=True)
                query=normalize_features(other);qt=torch.from_numpy(query).to('cuda:0');qn=torch.sum(qt*qt,dim=1,keepdim=True)
                token=hashlib.sha256(path.encode()).hexdigest()[:16]
                role='calibration' if path in spec['calibration'] else 'development_query'
                mask_checks.append({'class':cls,'image':path,'role':role,'cells':int(keep.size),
                                    'shared_kept':int(keep.sum()),'native_kept':int(native.sum()),
                                    'mask_disagreements':int(np.sum(keep!=native))})
                for seed in config['reference_seeds']:
                    cpu,gpu,norms=banks[seed];d,idx=nearest_gpu(gpu,norms,qt,qn,torch)
                    if pos==0:
                        ref_d,ref_idx=nearest(cpu,query);err=float(np.max(np.abs(ref_d-d)))
                        parity.append({'class':cls,'seed':seed,'max_abs':err,'index_disagreements':int(np.sum(ref_idx!=idx))})
                        if err>protocol['distance_parity_abs_tolerance']: raise ValueError('GPU_FAISS_PARITY_FAIL')
                    for arm in ARMS:
                        if arm=='global_1nn':score=baseline[(cls,seed,role,path)]
                        else:score=official_image_score(d,keep if arm=='register_shared_mask' else native)
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,'score':score})
                    if role=='development_query' and path in spec['queries']['anomaly']:
                        folder=output/cls/f'seed{seed}'/'k4';folder.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(folder/f'{token}.npz',register_shared_mask=np.where(keep.ravel(),d,0),
                                            register_native_mask=np.where(native.ravel(),d,0),shared_mask=keep,native_mask=native)
                if role == 'development_query' and path in spec['queries']['anomaly']:
                    save_json(output / f'geometry_{token}.json', geo)
                if (pos + 1) % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
        save_json(output / 'scores.json', scores)
        save_json(output / 'mask_checks.json', mask_checks)
        save_json(output / 'scoring_seal.json', {'scores_sha256': sha256(output / 'scores.json'),
                  'forwards': count, 'development_gt_mask_files_hashed_during_preflight': True, 'development_gt_masks_decoded_or_used_in_scoring': False})
        for row in selection['samples']:
            if row['role'] != 'development_query' or row['label'] != 'anomaly' or not row['mask']:
                continue
            token = hashlib.sha256(row['image'].encode()).hexdigest()[:16]
            geo = json.loads((output / f'geometry_{token}.json').read_text())
            mask = cv2.imread(str(ROOT / 'data/visa_p1/raw' / row['mask']), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError('GT_MASK_READ_FAIL')
            np.savez_compressed(output / f'gt_{token}.npz', occupancy=query_mask_occupancy(mask, geo['resized_hw'], geo['grid_hw']))
        save_json(output / 'parity.json', {'distance_checks': parity})
        save_json(output / 'completion.json', {'status': 'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE',
                  'forward_images': count, 'score_rows': len(scores), 'mask_checks': len(mask_checks),
                  'elapsed_seconds': time.monotonic()-start, 'distance_checks': len(parity), 'training_updates': 0})
    except Exception as exc:
        save_json(output / 'failure.json', {'status': 'FAILED_OR_BUDGET_STOP', 'error': str(exc),
                  'forward_images': count, 'elapsed_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
