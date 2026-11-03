"""Fixed reference-density correction with equal-marginal permuted control."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ARMS = ('global_1nn', 'l2_1nn', 'ldknn', 'permuted_density')
PROTOCOL = ROOT / 'research/outputs/reference_density_screen_v1/protocol.json'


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
    scores, parity, density_checks, permutations = [], [], [], []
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
                full = normalize_features(np.concatenate([cache[(ref,a)] for ref in refset for a in ANGLES]))
                cpu, gpu, norms = build_gpu_bank(full)
                n = len(full)
                if n <= 9: raise ValueError('DENSITY_BANK_TOO_SMALL')
                density = np.empty(n, dtype=np.float32)
                # Exact per-token Euclidean distance to 9 other token IDs; exclude only own ID.
                for begin in range(0, n, 512):
                    if time.monotonic()-start > protocol['wall_seconds_cap']:
                        raise RuntimeError('FROZEN_BUDGET_REACHED')
                    end = min(begin+512,n); q=gpu[begin:end]; qn=norms[begin:end,None]
                    d2=torch.clamp_min(qn+norms[None,:]-2*torch.mm(q,gpu.T),0)
                    rows=torch.arange(end-begin,device='cuda:0'); cols=torch.arange(begin,end,device='cuda:0')
                    d2[rows,cols]=float('inf')
                    density[begin:end]=torch.sqrt(torch.topk(d2,k=9,dim=1,largest=False,sorted=False).values).mean(dim=1).cpu().numpy()
                if not np.isfinite(density).all(): raise ValueError('INVALID_DENSITY')
                # Independently calculate a fixed 32-query sample with FAISS; self exclusion by identity.
                ids=np.linspace(0,n-1,32,dtype=np.int64)
                index=faiss.IndexFlatL2(cpu.shape[1]); index.add(cpu)
                ds, ix=index.search(cpu[ids].copy(), 10)
                check=[]
                for row,i in enumerate(ids):
                    vals=ds[row][ix[row]!=i][:9]
                    if len(vals)!=9: raise ValueError('DENSITY_CHECK_NEIGHBOR_COUNT')
                    check.append(float(np.sqrt(np.maximum(vals,0)).mean()))
                err=float(np.max(np.abs(density[ids]-np.asarray(check))))
                density_checks.append({'class':cls,'seed':seed,'rows':len(ids),'max_abs':err})
                if err > protocol['density_parity_abs_tolerance']: raise ValueError('DENSITY_FAISS_PARITY_FAIL')
                digest=hashlib.sha256(f'reference-density-v1|{cls}|{seed}|4'.encode()).hexdigest()
                perm=np.random.default_rng(int(digest[:16],16)).permutation(n)
                if len(np.unique(perm))!=n: raise ValueError('DENSITY_PERMUTATION_FAIL')
                banks[seed]={'full':(cpu,gpu,norms),'density':density,'permuted':density[perm]}
                print(f'DENSITY class={cls} seed={seed} n={n} seconds={time.monotonic()-start:.1f}',flush=True)
                permutations.append({'class':cls,'seed':seed,'n':n,'density_min':float(density.min()),
                                     'density_max':float(density.max()),'permutation_sha256':hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()})
            queries = spec['queries']['normal'] + spec['queries']['anomaly']
            for pos, path in enumerate(queries + spec['calibration']):
                feat, geo = extract(path, 0)
                np.random.seed(config['pca_random_state'])
                keep = model.compute_background_mask(feat, tuple(geo['grid_hw']), threshold=10, masking_type=True)
                query = normalize_features(feat)
                qt = torch.from_numpy(query).to('cuda:0')
                qn = torch.sum(qt * qt, dim=1, keepdim=True)
                token = hashlib.sha256(path.encode()).hexdigest()[:16]
                role = 'calibration' if path in spec['calibration'] else 'development_query'
                for seed in config['reference_seeds']:
                    group = banks[seed]
                    cpu,gpu,norms=group['full']
                    full,idx=nearest_gpu(gpu,norms,qt,qn,torch)
                    if pos == 0:
                        ref_d,ref_idx=nearest(cpu,query)
                        err=float(np.max(np.abs(ref_d-full)))
                        parity.append({'class':cls,'seed':seed,'max_abs':err,
                                       'index_disagreements':int(np.sum(ref_idx!=idx))})
                        if err > protocol['distance_parity_abs_tolerance']: raise ValueError('GPU_FAISS_PARITY_FAIL')
                    l2=np.sqrt(2*full)
                    maps={'global_1nn':full,'l2_1nn':l2,'ldknn':l2-group['density'][idx],
                          'permuted_density':l2-group['permuted'][idx]}
                    for arm,d in maps.items():
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,
                                       'role':role,'score':official_image_score(d,keep)})
                        maps[arm]=np.where(keep.ravel(),d,0)
                    if role == 'development_query' and path in spec['queries']['anomaly']:
                        folder = output / cls / f'seed{seed}' / 'k4'
                        folder.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(folder / f'{token}.npz', **maps)
                if role == 'development_query' and path in spec['queries']['anomaly']:
                    save_json(output / f'geometry_{token}.json', geo)
                if (pos + 1) % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
        save_json(output / 'scores.json', scores)
        save_json(output / 'permutations.json', permutations)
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
        save_json(output / 'parity.json', {'distance_checks': parity,'density_checks': density_checks})
        save_json(output / 'completion.json', {'status': 'SCORES_AND_GT_ANALYSIS_INPUTS_COMPLETE',
                  'forward_images': count, 'score_rows': len(scores), 'banks': len(permutations),
                  'elapsed_seconds': time.monotonic()-start, 'distance_checks': len(parity), 'training_updates': 0})
    except Exception as exc:
        save_json(output / 'failure.json', {'status': 'FAILED_OR_BUDGET_STOP', 'error': str(exc),
                  'forward_images': count, 'elapsed_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
