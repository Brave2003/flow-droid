"""Sensor-only metric prior for the opt-in RGB-D tracking experiment."""
from functools import lru_cache

import cv2
import numpy as np
import torch


@lru_cache(maxsize=8)
def _rectification_maps(shape, intrinsic, distortion):
    fx, fy, cx, cy = intrinsic
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return cv2.initUndistortRectifyMap(matrix, np.asarray(distortion), None, matrix,
                                     (shape[1], shape[0]), cv2.CV_32FC1)


def rectify_registered_depth(depth, intrinsic, distortion):
    """Match RGB's full-resolution undistortion without mixing depth edges."""
    if distortion is None or not np.any(distortion):
        return depth
    maps = _rectification_maps(tuple(depth.shape), tuple(intrinsic), tuple(distortion))
    return cv2.remap(depth, *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sensor_depth_prior(depth, image_shape, device):
    if depth is None or tuple(depth.shape) != tuple(image_shape):
        raise ValueError('sensor depth must be a 2D observation aligned with the tracking image')
    value = torch.as_tensor(depth, dtype=torch.float32, device=device)
    return torch.where(torch.isfinite(value) & (value > 0), value, torch.zeros_like(value))
