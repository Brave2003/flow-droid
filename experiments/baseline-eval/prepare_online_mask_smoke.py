#!/usr/bin/env python3
"""Create short live-tracker runs to validate online external masks."""
from pathlib import Path
import copy
import yaml

ROOT = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111')
CONTROL = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-uonly-tum-20261111/jobs/freiburg3_sitting_static/u_only.yaml')
base = yaml.safe_load(CONTROL.read_text())
for arm in ('none', 'yolo'):
    cfg = copy.deepcopy(base)
    cfg['max_frames'] = 150
    cfg['data']['output'] = str(ROOT / 'smoke-150' / arm / 'run')
    options = cfg['mapping']['flow4d']
    options.update(mask_source=arm, nonrigid_evidence=False, temporal_motion_support=False,
                   bidirectional_score=False, flow_validity_masking=True,
                   init_iterations=4, iterations=2, refine_iterations=4)
    if arm == 'yolo':
        options['mask_cache'] = str(ROOT / 'smoke-150' / 'yolo_masks')
    path = ROOT / 'smoke-150' / f'{arm}.yaml'
    with path.open('x') as handle:
        yaml.safe_dump(cfg, handle, sort_keys=True)
    print(path)
