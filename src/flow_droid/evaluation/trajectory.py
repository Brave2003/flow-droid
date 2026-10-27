"""Rigid-only trajectory metrics on explicit dataset frame IDs (C2W, meters)."""
import numpy as np


def frame_ids(values):
    ids = np.asarray(values)
    if (ids.ndim != 1 or not np.isfinite(ids).all() or (ids < 0).any()
            or not np.equal(ids, np.floor(ids)).all()):
        raise ValueError('frame IDs must be finite non-negative integers')
    ids = ids.astype(np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate frame IDs')
    return ids


def validate_poses(values):
    poses = np.asarray(values, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError('poses must be finite N x 4 x 4 C2W matrices')
    rotations = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
        raise ValueError('poses must be SE(3) transforms')
    return poses


def evaluate_poses(ids, estimates, ground_truth, gt_frame_ids=None):
    """Associate all estimates by frame ID. Never infer timestamps or fit scale.

    RPE uses consecutive available estimates, not necessarily adjacent input
    frames; every actual frame pair is included in the report.
    """
    ids = frame_ids(ids)
    estimates = validate_poses(estimates)
    ground_truth = validate_poses(ground_truth)
    gt_ids = frame_ids(np.arange(len(ground_truth)) if gt_frame_ids is None else gt_frame_ids)
    if len(ids) != len(estimates) or len(gt_ids) != len(ground_truth):
        raise ValueError('frame IDs and pose counts differ')
    if len(ids) < 3:
        raise ValueError('rigid alignment requires at least three poses')
    lookup = {int(value): index for index, value in enumerate(gt_ids)}
    if any(int(value) not in lookup for value in ids):
        raise ValueError('estimate frame ID has no ground truth')
    order = np.argsort(ids)
    ids, estimates = ids[order], estimates[order]
    target = ground_truth[[lookup[int(value)] for value in ids]]
    xyz, reference = estimates[:, :3, 3], target[:, :3, 3]
    centered = xyz - xyz.mean(axis=0)
    target_centered = reference - reference.mean(axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-9) < 2 or np.linalg.matrix_rank(target_centered, tol=1e-9) < 2:
        raise ValueError('rigid alignment is underconstrained for a stationary/collinear path')
    u, _, vt = np.linalg.svd(centered.T @ target_centered)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = reference.mean(axis=0) - rotation @ xyz.mean(axis=0)
    errors = np.linalg.norm(xyz @ rotation.T + translation - reference, axis=1)
    relative_est = np.linalg.inv(estimates[:-1]) @ estimates[1:]
    relative_gt = np.linalg.inv(target[:-1]) @ target[1:]
    relative_error = np.linalg.inv(relative_gt) @ relative_est
    rpe_t = np.linalg.norm(relative_error[:, :3, 3], axis=1)
    cosine = (np.trace(relative_error[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    rpe_r = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return {
        'protocol': 'explicit dataset frame IDs; C2W meters; SE(3), no scale fit',
        'matched': len(ids), 'matched_frame_ids': ids.tolist(),
        'alignment': {'type': 'se3', 'scale': 1., 'scale_estimated': False,
                      'rotation': rotation.tolist(), 'translation': translation.tolist()},
        'ate': {'rmse_m': float(np.sqrt(np.mean(errors ** 2))),
                'mean_m': float(errors.mean()), 'median_m': float(np.median(errors)),
                'max_m': float(errors.max())},
        'rpe': {'basis': 'consecutive matched poses', 'pairs': len(rpe_t),
                'frame_pairs': np.stack([ids[:-1], ids[1:]], axis=1).tolist(),
                'translation_errors_m': rpe_t.tolist(), 'rotation_errors_deg': rpe_r.tolist(),
                'translation_rmse_m': float(np.sqrt(np.mean(rpe_t ** 2))),
                'rotation_rmse_deg': float(np.sqrt(np.mean(rpe_r ** 2)))},
        'frames': [{'frame_id': int(frame), 'ate_m': float(error)} for frame, error in zip(ids, errors)],
    }
