"""Query-rotation nearest-reference source consistency development screen."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from common import ROOT, OUT, CONFIG, save_json, sha256, verify_selection
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ARMS = ('global_1nn', 'rotation_score', 'aligned_mean', 'source_consistency', 'shuffled_source', 'source_only')
PROTOCOL = ROOT / 'research/outputs/rotation_source_consistency_v1/protocol.json'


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
    scores, parity, geometry_checks = [], [], []
    from rotation_source_agreement_v1 import discordance, mismatch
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

    def extract_query_views(path):
        # Rotate only after official resize and top-left patch-grid crop. Rotating the
        # raw non-square image first shifts discarded borders after crop and misaligns grids.
        nonlocal count
        if count+4>protocol['max_forwards'] or time.monotonic()-start>protocol['wall_seconds_cap']:
            raise RuntimeError('FROZEN_BUDGET_REACHED')
        bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
        if bgr is None: raise ValueError('IMAGE_READ_FAIL')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        tensor,grid=model.prepare_image(rgb)
        resized=model.transform.transforms[0](Image.fromarray(rgb))
        geo=geometry((rgb.shape[1],rgb.shape[0]),(resized.height,resized.width),grid,0)
        result=[]
        for k in range(4):
            rotated=torch.rot90(tensor,k,dims=(1,2)).contiguous()
            hw=(int(rotated.shape[1]//14),int(rotated.shape[2]//14))
            result.append((model.extract_features(rotated),{'grid_hw':hw}))
            count+=1
        result[0]=(result[0][0],geo)
        return result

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
                banks[seed]=(*build_gpu_bank(full), np.cumsum([sum(len(cache[(ref,a)]) for a in ANGLES) for ref in refset]))
            queries = spec['queries']['normal'] + spec['queries']['anomaly']
            for pos, path in enumerate(queries + spec['calibration']):
                extracted=extract_query_views(path)
                feat, geo=extracted[0]
                np.random.seed(config['pca_random_state'])
                keep=model.compute_background_mask(feat,tuple(geo['grid_hw']),threshold=10,masking_type=True)
                original_hw=tuple(geo['grid_hw'])
                for k,(_,vgeo) in enumerate(extracted):
                    shape=tuple(vgeo['grid_hw'])
                    expected=original_hw if k%2==0 else original_hw[::-1]
                    if shape!=expected: raise ValueError('ROTATED_GRID_SHAPE_MISMATCH')
                query=[normalize_features(f) for f,_ in extracted]
                tensors=[torch.from_numpy(x).to('cuda:0') for x in query]
                norms=[torch.sum(t*t,dim=1,keepdim=True) for t in tensors]
                token=hashlib.sha256(path.encode()).hexdigest()[:16]
                role='calibration' if path in spec['calibration'] else 'development_query'
                for seed in config['reference_seeds']:
                    cpu,gpu,bnorm,ends=banks[seed]
                    views=[];source_grids=[]
                    for k,((_,vgeo),q,qt,qn) in enumerate(zip(extracted,query,tensors,norms)):
                        d,idx=nearest_gpu(gpu,bnorm,qt,qn,torch)
                        if pos==0:
                            ref_d,ref_idx=nearest(cpu,q)
                            err=float(np.max(np.abs(ref_d-d)))
                            parity.append({'class':cls,'seed':seed,'rotation_k':k,'max_abs':err,
                                           'index_disagreements':int(np.sum(ref_idx!=idx))})
                            if err>protocol['distance_parity_abs_tolerance'] or np.any(ref_idx!=idx): raise ValueError('GPU_FAISS_PROVENANCE_FAIL')
                        restored=np.rot90(d.reshape(tuple(vgeo['grid_hw'])),-k)
                        if restored.shape!=original_hw: raise ValueError('INVERSE_GRID_SHAPE_FAIL')
                        views.append(np.ascontiguousarray(restored))
                        source=np.searchsorted(ends,idx,side='right').reshape(tuple(vgeo['grid_hw']));source=np.rot90(source,-k)
                        if source.shape!=original_hw or np.any(source>3): raise ValueError('SOURCE_GRID_FAIL')
                        source_grids.append(np.ascontiguousarray(source,dtype=np.int8))
                    sources=np.stack(source_grids);dis=discordance(sources);shuffled=discordance(mismatch(sources));aligned=np.mean(np.stack(views),axis=0)
                    raw={'global_1nn':views[0],'rotation_score':views[0],'aligned_mean':aligned,'source_consistency':views[0]*(1.+dis),'shuffled_source':views[0]*(1.+shuffled),'source_only':dis}
                    maps={}
                    for arm,d in raw.items():
                        score=(sum(official_image_score(v.ravel(),keep) for v in views)/4 if arm=='rotation_score' else official_image_score(d.ravel(),keep))
                        if not np.isfinite(score):raise ValueError('NONFINITE_SCORE')
                        scores.append({'image':path,'class_name':cls,'seed':seed,'k':4,'arm':arm,'role':role,'score':score});maps[arm]=np.where(keep.ravel(),d.ravel(),0)
                    if torch.cuda.max_memory_allocated()>protocol['gpu_allocated_bytes_cap']:raise RuntimeError('GPU_MEMORY_CAP')
                    if role=='development_query' and path in spec['queries']['anomaly']:
                        folder=output/cls/f'seed{seed}'/'k4';folder.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(folder/f'{token}.npz',**maps,source_grids=sources,keep_mask=np.asarray(keep,dtype=bool).reshape(original_hw))
                if pos==0:
                    geometry_checks.append({'class':cls,'image':path,'original_grid':list(original_hw),
                                            'rotated_grids':[list(g['grid_hw']) for _,g in extracted]})
                if role == 'development_query' and path in spec['queries']['anomaly']:
                    save_json(output / f'geometry_{token}.json', geo)
                if (pos + 1) % 16 == 0:
                    print(f'PROGRESS class={cls} inputs={pos+1} forwards={count} seconds={time.monotonic()-start:.1f}', flush=True)
        save_json(output / 'scores.json', scores)
        save_json(output / 'geometry_checks.json', geometry_checks)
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
                  'forward_images': count, 'score_rows': len(scores), 'geometry_checks': len(geometry_checks),
                  'elapsed_seconds': time.monotonic()-start, 'distance_checks': len(parity), 'training_updates': 0})
    except Exception as exc:
        save_json(output / 'failure.json', {'status': 'FAILED_OR_BUDGET_STOP', 'error': str(exc),
                  'forward_images': count, 'elapsed_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
