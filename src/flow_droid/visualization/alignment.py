"""Rigid GT/estimate alignment used only for display."""

from __future__ import annotations

import numpy as np


def align_gt_to_estimate(
    gt_c2w: np.ndarray, estimated_c2w: np.ndarray
) -> np.ndarray:
    """Return the rigid transform that maps the first GT pose to estimate.

    This is a display alignment, not a metric. It uses the first matched pair
    so the GT trajectory line does not jump as more keyframes arrive.
    """

    gt = np.asarray(gt_c2w, dtype=np.float64)
    estimate = np.asarray(estimated_c2w, dtype=np.float64)
    if gt.shape != (4, 4) or estimate.shape != (4, 4):
        raise ValueError("poses must be 4x4")
    if not np.isfinite(gt).all() or not np.isfinite(estimate).all():
        raise ValueError("poses must be finite")
    return estimate @ np.linalg.inv(gt)


def apply_alignment(transform: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Apply a rigid display transform to a camera-to-world pose."""

    transform = np.asarray(transform, dtype=np.float64)
    c2w = np.asarray(c2w, dtype=np.float64)
    if transform.shape != (4, 4) or c2w.shape != (4, 4):
        raise ValueError("poses must be 4x4")
    return transform @ c2w
