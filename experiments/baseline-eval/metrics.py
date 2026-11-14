"""Metrics for exported RGB-D renders and camera-to-world trajectories."""
import numpy as np


def psnr_pair(pred, target, depth):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    depth = np.asarray(depth)
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 3 or depth.shape != pred.shape[:2]:
        raise ValueError('RGB and depth grid shapes do not match')
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('non-finite RGB')
    if pred.min() < 0 or pred.max() > 1 or target.min() < 0 or target.max() > 1:
        raise ValueError('RGB must be normalized to [0, 1]')
    squared_error = (pred - target) ** 2
    mask = (target > 0) & (np.isfinite(depth) & (depth > 0))[..., None]
    full = float(-10 * np.log10(max(float(squared_error.mean()), 1e-12)))
    valid = float(-10 * np.log10(max(float(squared_error[mask].mean()), 1e-12))) if mask.any() else None
    return valid, full


def ate_se3(estimated, reference):
    """Translation ATE RMSE after rigid alignment; no scale fitting, meters."""
    estimated = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if estimated.shape != reference.shape or estimated.ndim != 2 or estimated.shape[1] != 3 or len(estimated) < 3:
        raise ValueError('at least three paired 3D positions required')
    if not np.isfinite(estimated).all() or not np.isfinite(reference).all():
        raise ValueError('non-finite positions')
    a = estimated - estimated.mean(axis=0)
    b = reference - reference.mean(axis=0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError('trajectory is degenerate for rigid alignment')
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    aligned = a @ (u @ correction @ vt) + reference.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))
