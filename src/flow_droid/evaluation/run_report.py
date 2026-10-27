"""Read-only evaluation of retained DROID and original Flow4D trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .trajectory import evaluate_poses, frame_ids


def source_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def mapping_trajectory(ids, poses, ground_truth):
    """Evaluate actual rendering cameras; GT is never used by optimization."""
    if ground_truth is None:
        return {'trajectory': None, 'trajectory_unavailable_reason': 'no registered ground truth'}
    try:
        result = evaluate_poses(ids, poses, ground_truth)
    except ValueError as exc:
        return {'trajectory': None, 'trajectory_unavailable_reason': str(exc)}
    result['pose_provenance'] = 'actual rendering cameras; not causal per-frame tracking'
    return {'trajectory': result, 'trajectory_unavailable_reason': None}


def load_registered_tum(path, index_column=False):
    """GT rows must follow the dataset reader's association/filtering order.

    DROID's estimated full trajectory uses frame IDs in column zero; exported
    gt_poses.txt uses timestamps but its row number is the dataset frame ID.
    Raw, unassociated groundtruth.txt is NOT a substitute for gt_poses.txt.
    """
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 8 or not np.isfinite(values).all():
        raise ValueError('expected finite TUM rows: timestamp tx ty tz qx qy qz qw')
    ids = frame_ids(values[:, 0] if index_column else np.arange(len(values)))
    poses = np.repeat(np.eye(4)[None], len(values), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(values[:, 4:8]).as_matrix()
    poses[:, :3, 3] = values[:, 1:4]
    return ids, poses


def evaluate_droid_run(run_dir, ground_truth=None, start_frame=0, end_frame=None):
    root = Path(run_dir)
    gt_path = Path(ground_truth) if ground_truth is not None else root / 'gt_poses.txt'
    gt_ids, gt = load_registered_tum(gt_path) if gt_path.is_file() else (None, None)

    def measure(ids, poses):
        if gt is None:
            return None, 'no registered ground truth file'
        try:
            ids = frame_ids(ids)
            selected = ids >= start_frame
            if end_frame is not None:
                selected &= ids < end_frame
            return evaluate_poses(ids[selected], np.asarray(poses)[selected], gt, gt_ids), None
        except ValueError as exc:
            return None, str(exc)

    sources = {'ground_truth': source_record(gt_path)} if gt is not None else {}
    keyframes, full = None, None
    keyframe_reason, full_reason = 'no final keyframe archive', 'no offline-filled trajectory'
    video_path = root / 'video.npz'
    if video_path.is_file():
        with np.load(video_path) as video:
            keyframes, keyframe_reason = measure(video['timestamps'], video['poses'])
        sources['final_keyframes'] = source_record(video_path)
    full_path = root / 'traj/est_poses_full.txt'
    if full_path.is_file():
        ids, poses = load_registered_tum(full_path, index_column=True)
        full, full_reason = measure(ids, poses)
        sources['offline_filled'] = source_record(full_path)
    causal_path = root/'causal_trajectory.jsonl'
    causal, coverage, causal_offline = None, None, None
    causal_reason = 'no retained causal per-frame trajectory in this run format'
    if causal_path.is_file():
        rows = [json.loads(line) for line in causal_path.read_text().splitlines()]
        ids = frame_ids([row['frame_id'] for row in rows])
        selected_rows = [row for row in rows if row['frame_id'] >= start_frame
                         and (end_frame is None or row['frame_id'] < end_frame)]
        valid = [row for row in selected_rows if row['status'].startswith('tracked_')]
        counts = {status:sum(row['status']==status for row in selected_rows)
                  for status in ('warmup','failed','tracked_local','tracked_keyframe')}
        coverage = {**counts,'tracked':len(valid),'total_records':len(selected_rows)}
        eligible = len(selected_rows)-counts['warmup']
        coverage['failure_rate_after_warmup'] = counts['failed']/eligible if eligible else None
        coverage['tracked_fraction_total'] = len(valid)/len(selected_rows) if selected_rows else None
        causal, causal_reason = measure([row['frame_id'] for row in valid],[row['c2w'] for row in valid])
        sources['causal_online'] = source_record(causal_path)
        if valid and full_path.is_file():
            full_ids, full_poses = load_registered_tum(full_path,index_column=True)
            keep = np.isin(full_ids,[row['frame_id'] for row in valid])
            causal_offline, _ = measure(full_ids[keep],full_poses[keep])
    if not video_path.is_file() and not full_path.is_file() and not causal_path.is_file():
        raise FileNotFoundError('no video.npz or traj/est_poses_full.txt in run directory')
    return {'sources': sources, 'causal_online': causal,'causal_coverage':coverage,
            'offline_on_causal_frames':causal_offline,'causal_online_unavailable_reason':causal_reason,
            'final_keyframes': keyframes, 'final_keyframes_unavailable_reason': keyframe_reason,
            'offline_filled': full, 'offline_filled_unavailable_reason': full_reason}


def evaluate_flow4d_json(path, start_frame=0, end_frame=None):
    """Original Flow4D eval_ate stores C2W matrices and dataset frame IDs."""
    payload = json.loads(Path(path).read_text())
    ids = frame_ids(payload['trj_id'])
    selected = ids >= start_frame
    if end_frame is not None:
        selected &= ids < end_frame
    result = evaluate_poses(ids[selected], np.asarray(payload['trj_est'])[selected],
                            np.asarray(payload['trj_gt'])[selected], ids[selected])
    result['source'] = source_record(path)
    result['pose_provenance'] = 'original Flow4D saved frame poses; causal status not established'
    return result


def reconstruction_reports(run_dir, system='flow-droid'):
    reports = {}
    for phase, original_phase in (('before_refine', 'before_opt'), ('after_refine', 'after_opt')):
        path = (Path(run_dir) / 'psnr' / original_phase / 'final_result.json' if system == 'flow4d'
                else Path(run_dir) / 'flow4d' / phase / 'metrics.json')
        if path.is_file():
            metrics = json.loads(path.read_text())
            reports[phase] = {'source': source_record(path), 'metrics': metrics,
                             'evaluation_frame_ids_verified': system != 'flow4d' and bool(metrics.get('frames'))}
            if system == 'flow4d':
                reports[phase]['comparison_note'] = (
                    'Original aggregate lacks evaluated frame IDs; verify views/masks/budgets before comparison')
    return reports
