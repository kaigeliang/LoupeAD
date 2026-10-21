"""A shared export contract, not a shared anomaly detector or score normalization."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np


@dataclass
class DiagnosticRecord:
    model: str
    sample_id: str
    geometry: dict
    image_scores: dict
    maps: dict
    provenance: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def validate(self):
        if self.model not in {'anomalydino', 'anomalyclip', 'remp_ad'}:
            raise ValueError('Unknown model')
        if not self.sample_id or not self.geometry:
            raise ValueError('Sample identity and geometry required')
        # Scoring records intentionally exclude labels and GT; evaluator joins by sample ID.
        if any(key in self.metadata for key in ['gt', 'label', 'anomaly_mask']):
            raise ValueError('Do not inject ground truth into scorer records')
        for name, value in self.maps.items():
            a = np.asarray(value)
            if a.ndim not in (2, 3) or not np.isfinite(a).all():
                raise ValueError(f'Invalid map stage: {name}')
        for key, value in self.image_scores.items():
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f'Invalid image score: {key}')
        for name, value in self.provenance.items():
            if np.asarray(value).dtype.kind == 'O':
                raise ValueError(f'Object arrays forbidden: {name}')
        return self

    def export(self, directory):
        self.validate()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(directory / 'stages.npz',
                            **{f'map__{k}': v for k, v in self.maps.items()},
                            **{f'source__{k}': v for k, v in self.provenance.items()})
        manifest = dict(schema='three-model-stage-record-v1', model=self.model,
                        sample_id=self.sample_id, geometry=self.geometry,
                        image_scores=self.image_scores, metadata=self.metadata,
                        arrays={k: list(np.asarray(v).shape) for k, v in self.maps.items()})
        (directory / 'record.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def tail_scores(native):
    """Offline diagnostic baselines only; never replace official score silently."""
    a = np.asarray(native).reshape(-1).astype(np.float64)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Invalid native scores')
    k = max(1, int(len(a) * .01))
    return dict(native_max=float(a.max()), native_top1_percent=float(np.sort(a)[-k:].mean()))


def finalize_remp_cohort(global_scores, map_maxima, cohort_ids):
    """Pinned official per-class cohort scaling; not a deployment calibration rule.

    Call separately for each class/seed/K. Constant cohorts are explicitly undefined,
    because the original code divides by zero; no invented fallback is a reproduction.
    """
    g, m = np.asarray(global_scores, dtype=float), np.asarray(map_maxima, dtype=float)
    if g.shape != m.shape or g.ndim != 1 or len(g) != len(cohort_ids) or not len(g):
        raise ValueError('Cohort shape mismatch')
    if len(set(cohort_ids)) != len(cohort_ids) or not np.isfinite(g).all() or not np.isfinite(m).all():
        raise ValueError('Invalid cohort')
    if m.max() == m.min():
        raise ValueError('OFFICIAL_COHORT_MINMAX_UNDEFINED_CONSTANT_INPUT')
    return .5 * (g + (m - m.min()) / (m.max() - m.min()))


def wrap_anomalydino(sample_id, geometry, native_masked, native_unmasked, post_map,
                     official_image_score, source_arrays, **metadata):
    """Bridge existing P1 exports without rerunning DINO or changing its mask/top1%."""
    import cv2
    post_map = np.asarray(post_map)
    prepost = cv2.resize(np.asarray(native_masked), (post_map.shape[1], post_map.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    scores = dict(official=float(official_image_score), **tail_scores(native_masked))
    return DiagnosticRecord('anomalydino', sample_id, geometry, scores,
                            dict(native=native_masked, native_pre_mask=native_unmasked,
                                 prepost=prepost, post=post_map), source_arrays, metadata).validate()
