"""Fixed-trajectory mask-source ablation; omitted policy preserves native behavior."""
from pathlib import Path

import numpy as np


def configure_mask_source(options):
    """Normalize an explicitly selected study arm before constructing the mapper."""
    source = options.get('mask_source')
    if source is None:
        return
    if source not in ('u_support', 'u_only', 'yolo', 'none'):
        raise ValueError(f'unsupported mask source: {source}')
    if source == 'yolo' and not options.get('mask_cache'):
        raise ValueError('YOLO mask source requires an explicit mask cache')
    options['nonrigid_evidence'] = source == 'u_support'
    options['temporal_motion_support'] = source == 'u_support'
    options['bidirectional_score'] = False
    # Invalid optical-flow values must be excluded identically in all arms.
    options['flow_validity_masking'] = True


def external_static_mask(source, frame, shape, cache):
    """Return the static complement without resizing or guessing cache semantics."""
    if source == 'none':
        return np.ones(shape, dtype=bool)
    if source != 'yolo':
        raise ValueError('external mask requires yolo or none policy')
    with np.load(Path(cache) / f'{int(frame)}.npz', allow_pickle=False) as saved:
        dynamic = saved['dynamic']
        if dynamic.dtype != np.bool_ or dynamic.shape != tuple(shape):
            raise ValueError(f'invalid YOLO mask for frame {frame}: {dynamic.dtype}, {dynamic.shape}')
        return ~dynamic
