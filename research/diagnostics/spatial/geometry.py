"""GT-only geometry; preserve original connected-component identities."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
from scipy.ndimage import label


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple
    resized_hw: tuple
    crop_yxhw: tuple
    native_hw: tuple
    map_hw: tuple
    map_frame: str

    def __post_init__(self):
        for key in ['original_hw','resized_hw','crop_yxhw','native_hw','map_hw']:
            object.__setattr__(self,key,tuple(getattr(self,key)))

    def validate(self):
        for shape in [self.original_hw, self.resized_hw, self.native_hw, self.map_hw]:
            if len(shape) != 2 or any(not isinstance(v, (int, np.integer)) or v <= 0 for v in shape):
                raise ValueError('Positive integer HW required')
        if len(self.crop_yxhw) != 4 or any(not isinstance(v, (int, np.integer)) for v in self.crop_yxhw):
            raise ValueError('Integer crop y,x,h,w required')
        y, x, h, w = self.crop_yxhw
        if min(y, x) < 0 or min(h, w) <= 0 or y+h > self.resized_hw[0] or x+w > self.resized_hw[1]:
            raise ValueError('Crop outside resized image')
        if self.map_frame not in {'original', 'crop'}:
            raise ValueError('Declare original or crop map frame explicitly')
        if self.map_frame == 'original' and tuple(self.map_hw) != tuple(self.original_hw):
            raise ValueError('Original-frame map must have original HW')
        return self

    def to_dict(self):
        self.validate()
        return asdict(self)


def binary_mask(mask):
    a = np.asarray(mask)
    if a.ndim != 2 or a.size == 0 or not np.isfinite(a).all() or not set(np.unique(a)) <= {0, 1, 255}:
        raise ValueError('Expected binary 2D annotation')
    return a > 0


def resize(a, hw, interpolation):
    return cv2.resize(np.asarray(a, dtype=np.float32), (hw[1], hw[0]), interpolation=interpolation)


def project_annotation(mask, geometry):
    """Never infer geometry from array size, relabel a crop, or stretch GT implicitly.

    For original-frame AD maps, preserve original GT for full-frame evaluation,
    while reporting the physical crop footprint separately. The official AD map
    stretches the cropped grid back to original size; this is recorded, not repaired.
    Native occupancies use area resize then crop, retaining subpixel overlaps.
    """
    geometry.validate()
    raw = binary_mask(mask)
    if raw.shape != tuple(geometry.original_hw):
        raise ValueError('Original GT/geometry mismatch')
    ids, count = label(raw, np.ones((3, 3)))
    y, x, h, w = geometry.crop_yxhw
    footprint = np.zeros(geometry.resized_hw, dtype=np.float32)
    footprint[y:y+h, x:x+w] = 1
    valid = (resize(footprint, geometry.original_hw, cv2.INTER_NEAREST) > .5
             if geometry.map_frame == 'original' else np.ones(geometry.map_hw, dtype=bool))
    rows = []
    for component in range(1, count+1):
        source = ids == component
        area = resize(source, geometry.resized_hw, cv2.INTER_AREA)[y:y+h, x:x+w]
        occupancy = resize(area, geometry.native_hw, cv2.INTER_AREA)
        nearest = resize(source, geometry.resized_hw, cv2.INTER_NEAREST)[y:y+h, x:x+w]
        dense = source.copy() if geometry.map_frame == 'original' else resize(nearest, geometry.map_hw, cv2.INTER_NEAREST) > .5
        native_visible = bool(occupancy.any())
        dense_visible = bool((dense & valid).any())
        status = 'COVERED' if native_visible and dense_visible else 'NOT_COVERED'
        rows.append(dict(component_id=component, original_area=int(source.sum()),
                         native_occupancy=occupancy, map_mask=dense,
                         covered_mask=(dense & valid) if status == 'COVERED' else np.zeros(geometry.map_hw, bool),
                         status=status, native_visible=native_visible, dense_visible=dense_visible,
                         native_occupancy_mass=float(occupancy.sum())))
    full_gt = np.logical_or.reduce([c['map_mask'] for c in rows]) if rows else np.zeros(geometry.map_hw, bool)
    return dict(components=rows, full_gt=full_gt, valid_mask=valid,
                frame=geometry.map_frame,
                note='full frame and covered diagnosis are separate; NOT_COVERED is never silently dropped')
