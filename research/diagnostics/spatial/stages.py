"""Immutable, hash-checked stage cache over ALREADY COMPUTED AD/AC scores."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import numpy as np
from .geometry import Geometry

ROLES = {'calibration_fit', 'calibration_threshold', 'development_query'}
FORBIDDEN = {'gt', 'label', 'labels', 'mask', 'anomaly_mask', 'ground_truth'}


def reject_gt(value):
    if isinstance(value, dict):
        if any(str(k).lower() in FORBIDDEN for k in value):
            raise ValueError('GT must join in evaluator after export')
        for v in value.values():
            reject_gt(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            reject_gt(v)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class StageBundle:
    model: str
    sample_id: str
    class_name: str
    role: str
    geometry: Geometry
    official_image_score: float
    maps: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        # Copies make later mutation of upstream tensors/arrays irrelevant.
        self.maps = {k: np.array(v, copy=True) for k, v in self.maps.items()}
        for a in self.maps.values():
            a.setflags(write=False)
        self.metadata = json.loads(json.dumps(self.metadata, allow_nan=False))
        self.validate()

    def validate(self):
        self.geometry.validate()
        if self.model not in {'anomalydino', 'anomalyclip'} or self.role not in ROLES:
            raise ValueError('Only AD/AC selected roles are prepared; confirmation refused')
        if not all(isinstance(v, str) and v for v in [self.sample_id, self.class_name]):
            raise ValueError('Sample and class identity required')
        if not np.isfinite(self.official_image_score):
            raise ValueError('Official image score must remain finite and unchanged')
        if not {'native', 'prepost', 'post'} <= set(self.maps):
            raise ValueError('Missing native/prepost/post stage')
        expected = {'native': self.geometry.native_hw, 'native_pre_mask': self.geometry.native_hw,
                    'prepost': self.geometry.map_hw, 'post': self.geometry.map_hw}
        for k, a in self.maps.items():
            if a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or not a.size:
                raise ValueError('Only finite numeric stage arrays permitted')
            if k == 'native_layers':
                if a.ndim != 3 or tuple(a.shape[1:]) != tuple(self.geometry.native_hw):
                    raise ValueError('Native layers geometry mismatch')
            elif k not in expected or a.shape != tuple(expected[k]):
                raise ValueError('Unknown stage or geometry mismatch')
        reject_gt(self.metadata)
        return self

    def export(self, directory):
        self.validate()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(path/'stages.npz', **self.maps)
        record = dict(schema='spatial-stage-cache-v1', model=self.model, sample_id=self.sample_id,
                      class_name=self.class_name, role=self.role, geometry=self.geometry.to_dict(),
                      official_image_score=float(self.official_image_score), metadata=self.metadata,
                      array_sha256=digest(path/'stages.npz'),
                      arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k,v in self.maps.items()})
        (path/'record.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')

    @classmethod
    def load(cls, directory):
        p = Path(directory)
        d = json.loads((p/'record.json').read_text())
        if d['schema'] != 'spatial-stage-cache-v1' or digest(p/'stages.npz') != d['array_sha256']:
            raise ValueError('Stage cache schema/hash mismatch')
        with np.load(p/'stages.npz', allow_pickle=False) as z:
            if set(z.files) != set(d['arrays']):
                raise ValueError('Stage cache array inventory mismatch')
            maps = {k: z[k] for k in z.files}
        for k, a in maps.items():
            if list(a.shape) != d['arrays'][k]['shape'] or str(a.dtype) != d['arrays'][k]['dtype']:
                raise ValueError('Stage cache shape/dtype mismatch')
        return cls(d['model'], d['sample_id'], d['class_name'], d['role'], Geometry(**d['geometry']),
                   d['official_image_score'], maps, d['metadata'])


def from_record(record, *, geometry, class_name, role):
    """Bridge old pinned DiagnosticRecord without changing it or running encoders.

    The caller must supply complete original/resize/crop/map-frame geometry.
    Existing records with only input_hw are intentionally insufficient.
    """
    record.validate()
    maps = {k: record.maps[k] for k in ['native', 'prepost', 'post', 'native_pre_mask', 'native_layers'] if k in record.maps}
    return StageBundle(record.model, record.sample_id, class_name, role, geometry,
                       record.image_scores['official'], maps, record.metadata)
