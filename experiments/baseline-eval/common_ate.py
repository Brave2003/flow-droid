"""Compare saved trajectories against Flow-Droid's per-frame reference poses.

This is an offline post-processing protocol; it does not re-run or change SLAM.
MonoGS BONN needs its verified, constant initial affine camera factor removed
before metric-scale SE(3) alignment. Original scores are retained separately.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from metrics import ate_se3


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_frame_timestamps(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if (actual.ndim != 1 or actual.shape != expected.shape or
            not np.isfinite(actual).all() or not np.isfinite(expected).all() or
            not np.allclose(actual, expected, rtol=0, atol=1e-6)):
        raise ValueError('RGB frame timestamp mismatch')


def canonicalize_monogs_bonn(estimated, initial_reference):
    estimated = np.asarray(estimated, dtype=np.float64)
    initial_reference = np.asarray(initial_reference, dtype=np.float64)
    if estimated.ndim != 3 or estimated.shape[1:] != (4, 4) or len(estimated) < 3:
        raise ValueError('estimated trajectory must be Nx4x4')
    if initial_reference.shape != (4, 4) or not np.isfinite(estimated).all() or not np.isfinite(initial_reference).all():
        raise ValueError('invalid initial matrix or trajectory')
    if not np.allclose(estimated[0], initial_reference, rtol=0, atol=1e-5):
        raise ValueError('MonoGS initial estimated pose differs from initial reference')
    result = np.linalg.inv(initial_reference) @ estimated
    rotations = result[:, :3, :3]
    gram = np.swapaxes(rotations, 1, 2) @ rotations
    if (not np.allclose(result[:, 3, :], [0, 0, 0, 1], rtol=0, atol=1e-5) or
            not np.allclose(gram, np.eye(3), rtol=0, atol=1e-3) or
            not np.allclose(np.linalg.det(rotations), 1, rtol=0, atol=1e-3)):
        raise ValueError('recovered MonoGS poses are not rigid')
    return result


def read_indexed_trajectory(path, count):
    rows = np.atleast_2d(np.loadtxt(path, dtype=np.float64))
    if rows.shape != (count, 8) or not np.isfinite(rows).all():
        raise ValueError(f'invalid trajectory shape or values: {path}')
    if not np.array_equal(rows[:, 0], np.arange(count)):
        raise ValueError(f'trajectory frame indices differ: {path}')
    return rows[:, 1:4]


def reference_and_times(path, count):
    rows = np.atleast_2d(np.loadtxt(path, dtype=np.float64))
    if rows.shape != (count, 8) or not np.isfinite(rows).all():
        raise ValueError(f'invalid Flow-Droid reference: {path}')
    return rows[:, 1:4], rows[:, 0]


def near(actual, expected, *, message, tolerance=1e-5):
    if not np.allclose(actual, expected, rtol=0, atol=tolerance):
        raise ValueError(message)


def run_scene(scene):
    count = scene['frames']
    flow_gt_path = Path(scene['flow_gt'])
    target, timestamps = reference_and_times(flow_gt_path, count)
    rows = []
    gt_digest = sha256(flow_gt_path)
    first_pose_timestamps = None
    for method in scene['baselines']:
        manifest_path = Path(method['manifest'])
        manifest = json.loads(manifest_path.read_text())
        frames = manifest['frames']
        if len(frames) != count or [x['frame_id'] for x in frames] != list(range(count)):
            raise ValueError(f'{scene["scene"]}/{method["method"]}: frame IDs differ')
        validate_frame_timestamps([float(x['rgb_timestamp']) for x in frames], timestamps)
        pose_times = [str(x['pose_timestamp']) for x in frames]
        if first_pose_timestamps is None:
            first_pose_timestamps = pose_times
        elif pose_times != first_pose_timestamps:
            raise ValueError(f'{scene["scene"]}: baseline GT association timestamps differ')
        pose_path = Path(method['poses'])
        with np.load(pose_path, allow_pickle=False) as poses:
            estimated = np.asarray(poses['estimated_c2w'], dtype=np.float64)
            raw_reference = np.asarray(poses['ground_truth_c2w'], dtype=np.float64)
        if estimated.shape != (count, 4, 4) or raw_reference.shape != (count, 4, 4):
            raise ValueError(f'{scene["scene"]}/{method["method"]}: pose array shape differs')
        if not np.isfinite(estimated).all() or not np.isfinite(raw_reference).all():
            raise ValueError('non-finite pose array')
        normalized_reference = np.linalg.inv(raw_reference[0]) @ raw_reference
        near(normalized_reference[:, :3, 3], target,
             message=f'{scene["scene"]}/{method["method"]}: normalized GT differs')
        old_score = ate_se3(estimated[:, :3, 3], raw_reference[:, :3, 3])
        near(old_score * 100, method['reported_ate_cm'], message='stored ATE cannot be reproduced')
        canonicalized = scene['dataset'] == 'BONN' and method['method'] == 'monogs'
        if canonicalized:
            estimated = canonicalize_monogs_bonn(estimated, raw_reference[0])
        score = ate_se3(estimated[:, :3, 3], target)
        rows.append({'method': method['method'], 'dataset': scene['dataset'],
                     'sequence': scene['sequence'], 'frames': count,
                     'common_reference_ate_cm': score * 100,
                     'previous_reference_ate_cm': method['reported_ate_cm'],
                     'monogs_initial_affine_removed': canonicalized,
                     'poses': str(pose_path), 'poses_sha256': sha256(pose_path),
                     'manifest': str(manifest_path), 'manifest_sha256': sha256(manifest_path),
                     'reference': str(flow_gt_path), 'reference_sha256': gt_digest})

    tracker = scene['droidw']
    tracker_gt_path = Path(tracker['gt'])
    tracker_gt, tracker_times = reference_and_times(tracker_gt_path, count)
    validate_frame_timestamps(tracker_times, timestamps)
    near(tracker_gt, target, message=f'{scene["scene"]}: DROID-W GT differs')
    tracker_estimate = read_indexed_trajectory(tracker['trajectory'], count)
    with np.load(tracker['prior_reference'], allow_pickle=False) as source:
        prior_reference = np.asarray(source['ground_truth_c2w'], dtype=np.float64)
    if prior_reference.shape != (count, 4, 4) or not np.isfinite(prior_reference).all():
        raise ValueError('invalid DROID-W previous reference')
    old_score = ate_se3(tracker_estimate, prior_reference[:, :3, 3])
    near(old_score * 100, tracker['reported_ate_cm'], message='stored DROID-W ATE cannot be reproduced')
    rows.append({'method': 'droid-w', 'dataset': scene['dataset'], 'sequence': scene['sequence'],
                 'frames': count, 'common_reference_ate_cm': ate_se3(tracker_estimate, target) * 100,
                 'previous_reference_ate_cm': tracker['reported_ate_cm'],
                 'poses': tracker['trajectory'], 'poses_sha256': sha256(tracker['trajectory']),
                 'reference': str(flow_gt_path), 'reference_sha256': gt_digest})

    flow_estimate = read_indexed_trajectory(scene['flow_trajectory'], count)
    own_score = ate_se3(flow_estimate, target)
    near(own_score, scene['flow_reported_ate_m'], message='stored Flow-Droid ATE cannot be reproduced')
    rows.append({'method': 'flow-droid', 'dataset': scene['dataset'], 'sequence': scene['sequence'],
                 'frames': count, 'common_reference_ate_cm': own_score * 100,
                 'previous_reference_ate_cm': scene['flow_reported_ate_m'] * 100,
                 'poses': scene['flow_trajectory'], 'poses_sha256': sha256(scene['flow_trajectory']),
                 'reference': str(flow_gt_path), 'reference_sha256': gt_digest})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_json', type=Path)
    args = parser.parse_args()
    request = json.loads(args.input_json.read_text())
    result, errors = [], []
    for scene in request['scenes']:
        try:
            result.extend(run_scene(scene))
        except Exception as exc:
            errors.append({'scene': scene.get('scene'), 'error': f'{type(exc).__name__}: {exc}'})
    print(json.dumps({'protocol': 'per-frame Flow-Droid GT, full trajectory, C2W translation; SE(3) no scale; MonoGS BONN removes verified initial affine camera factor',
                      'notes': ['Flow-Droid GT time column is RGB time; GT source timestamps are not independently confirmed by that column.',
                                'MonoGS normalization recovers the internal relative trajectory, but does not undo the influence of affine initialization on optimization.',
                                'Each method uses its own estimated trajectory; results are not fixed-pose replay.'],
                      'records': result, 'errors': errors}, ensure_ascii=False))


if __name__ == '__main__':
    main()
