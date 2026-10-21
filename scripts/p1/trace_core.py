"""Baseline 1NN scoring and match provenance; CPU numpy/FAISS only, no learned method."""
import cv2
import faiss
import numpy as np


def normalize_features(features):
    x = np.ascontiguousarray(features, dtype=np.float32).copy()
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Features must be finite nonzero N-by-D vectors')
    faiss.normalize_L2(x)
    return x


def nearest(bank, query):
    index = faiss.IndexFlatL2(bank.shape[1])
    index.add(np.ascontiguousarray(bank, dtype=np.float32))
    distances, matches = index.search(np.ascontiguousarray(query, dtype=np.float32), 1)
    return distances[:, 0] / 2, matches[:, 0]


def official_image_score(full_grid_distances, keep_mask):
    # Official detection.py fills an explicitly float64 zero grid before aggregation.
    out = np.where(keep_mask.ravel(), full_grid_distances.ravel(), 0.0).astype(np.float64)
    count = int(len(out) * 0.01)
    return float(np.max(out) if count == 0 else np.mean(np.sort(out)[::-1][:count]))


def geometry(original_wh, resized_hw, grid_hw, angle):
    w, h = original_wh
    affine = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return dict(original_wh=[w, h], resized_hw=list(resized_hw), grid_hw=list(grid_hw),
                rotation_degrees=angle, affine_original_to_rotated=affine.tolist(),
                interpolation='OpenCV INTER_LINEAR; BORDER_REFLECT_101',
                coordinates='patch center mapped to original pre-rotation image; not full receptive-field attribution')


def decode_matches(indices, blocks):
    """Block-compressed bank ordering -> reference ID, angle, row/col, inverse-warped center.

    Reflected-border coordinates remain outside the image and are flagged; they are not
    silently clamped to a misleading source pixel. Tied nearest neighbours are not causal evidence.
    """
    ends = np.array([b['offset'] + b['count'] for b in blocks])
    if np.any(indices < 0) or np.any(indices >= ends[-1]):
        raise ValueError('Nearest-neighbour index outside provenance catalog')
    block_ids = np.searchsorted(ends, indices, side='right')
    rows = np.empty(len(indices), dtype=np.int32)
    cols = rows.copy()
    angles = np.empty(len(indices), dtype=np.int16)
    centers = np.empty((len(indices), 2), dtype=np.float32)
    outside = np.empty(len(indices), dtype=bool)
    for bid in np.unique(block_ids):
        select = block_ids == bid
        b = blocks[int(bid)]
        local = indices[select] - b['offset']
        gh, gw = b['geometry']['grid_hw']
        rh, rw = b['geometry']['resized_hw']
        ow, oh = b['geometry']['original_wh']
        yy, xx = local // gw, local % gw
        rows[select], cols[select], angles[select] = yy, xx, b['angle']
        # center = ((cell + .5)*14) in pixel-boundary coordinates, then -.5 for OpenCV centers.
        rotated_xy = np.column_stack(((xx + .5) * 14 * ow / rw - .5,
                                      (yy + .5) * 14 * oh / rh - .5,
                                      np.ones(len(xx))))
        inverse = cv2.invertAffineTransform(np.array(b['geometry']['affine_original_to_rotated']))
        xy = rotated_xy @ inverse.T
        centers[select] = xy
        outside[select] = (xy[:, 0] < 0) | (xy[:, 0] > ow-1) | (xy[:, 1] < 0) | (xy[:, 1] > oh-1)
    return dict(source_block_id=block_ids.astype(np.int32), source_patch_row=rows,
                source_patch_col=cols, source_angle_degrees=angles,
                source_original_center_xy=centers, source_center_outside_original=outside)


def query_mask_occupancy(mask, resized_hw, grid_hw):
    """GT-only analysis after scoring: resized cell occupancy; never used to fit scores."""
    rh, rw = resized_hw
    gh, gw = grid_hw
    resized = cv2.resize((mask > 0).astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA)
    cropped = resized[:gh*14, :gw*14]
    return cropped.reshape(gh, 14, gw, 14).mean(axis=(1, 3))
