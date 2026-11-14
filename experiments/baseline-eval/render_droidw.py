#!/usr/bin/env python3
"""Evaluate an optional DROID-W Gaussian map on audited RGB-D frames.

The input poses include the official post-run trajectory filling. Rendering is
at DROID-W's 512x384 grid; reference RGB and aligned depth are taken from the
previously audited local baseline exports. No rendered images are saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path('/home/brave/code/baselines-reval/droid-w')
BASE = ROOT.parent
CODE = ROOT / 'code'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--dataset', choices=('bonn', 'tum'), required=True)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-upstream-keyframes', action='store_true')
    args = parser.parse_args()
    sys.path[:0] = [str(CODE), str(BASE / 'evaluator')]
    import cv2
    import numpy as np
    import torch
    from munch import munchify
    from scipy.spatial.transform import Rotation
    from common_grid import transform_bonn, transform_tum
    from metrics import psnr_pair
    from src import config
    from src.utils.camera_utils import Camera
    from src.utils.datasets import get_dataset
    from thirdparty.gaussian_splatting.gaussian_renderer import render
    from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
    from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2

    start = time.monotonic()
    job = args.job.resolve()
    cfg = config.load_config(str(job / 'config.yaml'))
    if not cfg['mapping']['enable'] or cfg['mapping']['full_resolution']:
        raise ValueError('expected a mapping-enabled run at its native tracking resolution')
    scene = Path(cfg['data']['output']) / cfg['scene']
    for path in (scene / 'final_gs.ply', scene / 'traj/est_poses_full.txt', scene / 'video.npz'):
        if not path.is_file():
            raise ValueError(f'official mapping output missing: {path}')
    audit = json.loads((ROOT / 'input-audit.json').read_text())
    matches = [x for x in audit['results'] if (x['dataset'], x['sequence']) ==
               (args.dataset, args.sequence)]
    if len(matches) != 1:
        raise ValueError('missing or ambiguous audited reference')
    reference = Path(matches[0]['gt_reference']).parent
    manifest = json.loads((reference / 'manifest.json').read_text())
    cfg['save_gt_poses'] = False
    dataset = get_dataset(cfg, device='cuda:0')
    count = len(dataset)
    frames = manifest['frames'][:count]
    if len(frames) != count or [f['frame_id'] for f in frames] != list(range(count)):
        raise ValueError('reference does not cover selected frames in order')
    traj_path = scene / 'traj/est_poses_full.txt'
    trajectory = np.atleast_2d(np.loadtxt(traj_path, dtype=np.float64))
    if (trajectory.shape != (count, 8) or not np.isfinite(trajectory).all() or
            not np.array_equal(trajectory[:, 0], np.arange(count))):
        raise ValueError('full estimated trajectory is incomplete or reordered')
    keyframes = np.load(scene / 'video.npz', allow_pickle=False)
    stamps = np.asarray(keyframes['timestamps'], dtype=int)
    poses = np.asarray(keyframes['poses'])
    if len(stamps) != len(poses) or np.any(stamps < 0) or np.any(stamps >= count):
        raise ValueError('keyframe poses are inconsistent')
    keyframe_index = {int(frame): i for i, frame in enumerate(stamps)}
    if len(keyframe_index) != len(stamps):
        raise ValueError('duplicate keyframe timestamps')
    sh_degree = 3 if cfg['mapping']['Training']['spherical_harmonics'] else 0
    gaussians = GaussianModel(sh_degree, config=cfg)
    gaussians.load_ply(str(scene / 'final_gs.ply'))
    pipe = munchify(cfg['mapping']['pipeline_params'])
    bg = torch.zeros(3, dtype=torch.float32, device='cuda:0')
    projection = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=dataset.fx, fy=dataset.fy,
                                      cx=dataset.cx, cy=dataset.cy,
                                      W=dataset.W_out, H=dataset.H_out).transpose(0, 1)
    transform = transform_bonn if args.dataset == 'bonn' else transform_tum
    cv2.setNumThreads(1)
    rows, keyframe_checks = [], []
    with torch.no_grad():
        for index, frame in enumerate(frames):
            if Path(frame['source_rgb']).resolve() != Path(dataset.color_paths[index]).resolve():
                raise ValueError(f'RGB association mismatch at frame {index}')
            if Path(frame['source_depth']).resolve() != Path(dataset.depth_paths[index]).resolve():
                raise ValueError(f'depth association mismatch at frame {index}')
            gt = np.load(reference / frame['gt_rgb'], allow_pickle=False)
            depth = np.load(reference / frame['gt_depth_m'], allow_pickle=False)
            _, target, aligned_depth = transform(gt, gt, depth)
            local_target = dataset.get_color(index)[0].permute(1, 2, 0).cpu().numpy()
            if target.shape != local_target.shape or not np.allclose(target, local_target, atol=1e-7, rtol=0):
                raise ValueError(f'reference RGB grid differs at frame {index}')
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = Rotation.from_quat(trajectory[index, 4:8]).as_matrix()
            pose[:3, 3] = trajectory[index, 1:4]
            if index in keyframe_index:
                pose = poses[keyframe_index[index]]
            w2c = torch.as_tensor(np.linalg.inv(pose), dtype=torch.float32, device='cuda:0')
            camera = Camera(index, None, None, w2c, projection, dataset.fx, dataset.fy,
                            dataset.cx, dataset.cy, dataset.fovx, dataset.fovy,
                            dataset.H_out, dataset.W_out, device='cuda:0')
            camera.update_RT(w2c[:3, :3], w2c[:3, 3])
            package = render(camera, gaussians, pipe, bg)
            if package is None:
                raise ValueError('Gaussian map is empty')
            prediction = package['render'].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            valid, full = psnr_pair(prediction, target, aligned_depth)
            rows.append({'frame_id': index, 'rgb_timestamp': frame['rgb_timestamp'],
                         'psnr_valid_db': valid, 'psnr_full_db': full})
            if args.check_upstream_keyframes and index in keyframe_index:
                k = keyframe_index[index]
                image = scene / 'plots_after_refine/rendered_images' / f'video_idx_{k}_kf_idx_{index}.png'
                if image.is_file():
                    saved = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB).astype(np.float64) / 255
                    error = float(np.mean(np.abs(saved - prediction)))
                    keyframe_checks.append({'frame_id': index, 'mean_absolute_rgb_error': error})
                    if error > 0.005:
                        raise ValueError(f'official keyframe render differs at frame {index}: {error}')
    if args.check_upstream_keyframes and not keyframe_checks:
        raise ValueError('no upstream keyframe images available for render verification')
    valid_values = [x['psnr_valid_db'] for x in rows if x['psnr_valid_db'] is not None]
    result = {'dataset': args.dataset, 'sequence': args.sequence, 'frame_count': count,
              'valid_psnr_frame_count': len(valid_values),
              'mean': {'psnr_valid_db': float(np.mean(valid_values)) if valid_values else None,
                       'psnr_full_db': float(np.mean([x['psnr_full_db'] for x in rows]))},
              'protocol': {'grid': 'direct DROID-W Gaussian rendering at 512x384',
                           'frames': 'all audited associated frames, post-run filled poses',
                           'reference': str(reference),
                           'valid_mask': 'positive finite aligned depth and positive reference RGB channel',
                           'aggregation': 'mean per-frame PSNR in dB'},
              'input_audit_sha256': digest(ROOT / 'input-audit.json'),
              'map_sha256': digest(scene / 'final_gs.ply'), 'trajectory_sha256': digest(traj_path),
              'reference_manifest_sha256': digest(reference / 'manifest.json'),
              'upstream_keyframe_checks': keyframe_checks, 'evaluation_wall_seconds': time.monotonic() - start,
              'frames': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print('RENDER_EVALUATED', count, result['mean'], 'keyframe_checks', len(keyframe_checks), flush=True)


if __name__ == '__main__':
    main()
