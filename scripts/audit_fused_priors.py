"""Reconstruct hybrid selection counts from retained keyframe priors and RGB-D."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.flow_droid.tracking.depth_prior import reliable_depth_prior, sensor_depth_prior
from src.utils.datasets import get_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = config.load_config(str(args.run_dir / 'cfg.yaml'))
    cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device='cpu')
    records = []
    for path in sorted((args.run_dir / 'mono_priors/depths').glob('*.npy')):
        frame = int(path.stem)
        _, _, depth, _ = reader[frame]
        sensor = sensor_depth_prior(depth, depth.shape, 'cpu')
        reliable = reliable_depth_prior(sensor)
        prior = torch.from_numpy(np.load(path))
        if prior.shape != reliable.shape or not torch.isfinite(prior).all():
            raise ValueError(f'invalid retained prior for frame {frame}')
        selected = reliable > 0
        if not torch.equal(prior[selected], reliable[selected]):
            raise ValueError(f'sensor gate mismatch for frame {frame}')
        records.append({'frame_id': frame, 'valid_sensor_pixels': int((sensor > 0).sum()),
                        'reliable_sensor_pixels': int(selected.sum()),
                        'learned_fallback_pixels': int(((~selected) & (prior > 0)).sum()),
                        'missing_pixels': int((prior <= 0).sum())})
    if not records:
        raise ValueError('no retained prior files')
    args.output.write_text(json.dumps({'method': 'reconstructed from saved priors and rectified sensor depth',
                                      'records': records}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
