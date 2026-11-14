"""Evaluate a complete baseline export; never fits poses or optimizes the map."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from metrics import psnr_pair, ate_se3


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.export.resolve()
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    frames = manifest['frames']
    count = manifest['frame_count']
    if len(frames) != count or [f['frame_id'] for f in frames] != list(range(count)):
        raise ValueError('export must contain each input frame in order')
    if any(float(x) != 0 for x in (manifest.get('distortion_coefficients') or [])) and not manifest.get('depth_alignment_verified', False):
        raise ValueError('nonzero distortion: depth-to-RGB grid alignment needs explicit verification')
    pose_path = root / 'poses.npz'
    with np.load(pose_path, allow_pickle=False) as poses:
        est = poses['estimated_c2w']
        gt = poses['ground_truth_c2w']
    if est.shape != (count, 4, 4) or gt.shape != est.shape:
        raise ValueError('pose arrays must cover every exported frame')
    records = []
    for frame in frames:
        files = [(root / frame[key]).resolve() for key in ('rendered_rgb', 'gt_rgb', 'gt_depth_m')]
        if any(not f.is_relative_to(root) for f in files):
            raise ValueError('export file must reside inside export directory')
        valid, full = psnr_pair(*(np.load(f, allow_pickle=False) for f in files))
        records.append({'frame_id': frame['frame_id'], 'rgb_timestamp': frame.get('rgb_timestamp'),
                        'gt_timestamp': frame.get('pose_timestamp'), 'keyframe': frame.get('is_keyframe'),
                        'psnr_valid': valid, 'psnr_full': full})
    valid = [r['psnr_valid'] for r in records if r['psnr_valid'] is not None]
    gt_times = [r['gt_timestamp'] for r in records if r['gt_timestamp'] is not None]
    result = {'source_manifest_sha256': digest(manifest_path), 'source_poses_sha256': digest(pose_path),
              'frame_count': count, 'valid_psnr_frame_count': len(valid),
              'metrics': {'psnr_valid_mean_db': float(np.mean(valid)) if valid else None,
                          'psnr_full_mean_db': float(np.mean([r['psnr_full'] for r in records])),
                          'ate_se3_rmse_m': ate_se3(est[:, :3, 3], gt[:, :3, 3])},
              'protocol': {'psnr_valid_mask': 'finite positive measured depth and positive reference RGB, per channel',
                           'psnr_full_mask': 'all pixels and RGB channels', 'psnr_aggregation': 'mean of per-frame dB',
                           'ate': 'SE(3)-aligned translation RMSE; no scale fitting; all exported poses',
                           'pose_association_max_dt_seconds': manifest.get('association_max_dt_seconds'),
                           'unique_gt_timestamps': len(set(gt_times)),
                           'render_convention': manifest.get('render_convention'),
                           'pose_convention': manifest.get('pose_convention')}, 'frames': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'output': str(args.output), 'frame_count': count, 'metrics': result['metrics']}, indent=2))


if __name__ == '__main__':
    main()
