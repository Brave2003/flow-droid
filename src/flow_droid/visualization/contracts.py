"""Immutable, framework-free contracts for the visualization layer.

The logger never touches live CUDA torch state. The native mapper converts its
rendered/GT images, poses and Gaussian parameters into these NumPy snapshots
before logging. This keeps visualization read-only and CPU-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

# Dataset ground-truth matrices are serialized with float32 precision; their
# orthonormality error can reach ~2e-5. This is still a rigid-pose check, not a
# metric alignment tolerance.
_SE3_ATOL = 1e-4
_TIME_BASES = frozenset({"seconds", "frame_index"})


class ContractError(ValueError):
    """Raised when a visualization snapshot violates its schema."""


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


def _validate_se3(matrix: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (4, 4):
        raise ContractError(f"{name} must be (4, 4), got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError(f"{name} contains NaN or infinity")
    if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ContractError(f"{name} last row must be [0, 0, 0, 1]")
    rotation = array[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=_SE3_ATOL):
        raise ContractError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=_SE3_ATOL):
        raise ContractError(f"{name} determinant must be +1")
    return array


def _float_array(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ContractError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError(f"{name} contains NaN or infinity")
    return array


@dataclass(frozen=True)
class GaussianSnapshot:
    """Subsampled Gaussian parameters in world coordinates."""

    means: np.ndarray
    scales: np.ndarray
    rotations_xyzw: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=np.float32)
        if means.ndim != 2 or means.shape[1] != 3:
            raise ContractError("gaussian means must be [N, 3]")
        count = means.shape[0]
        scales = _float_array(self.scales, (count, 3), "gaussian scales")
        rotations = _float_array(
            self.rotations_xyzw, (count, 4), "gaussian rotations"
        )
        colors = _float_array(self.colors, (count, 3), "gaussian colors")
        opacities = _float_array(self.opacities, (count,), "gaussian opacities")
        if count and (scales <= 0.0).any():
            raise ContractError("gaussian scales must be positive")
        if count and ((colors < 0.0) | (colors > 1.0)).any():
            raise ContractError("gaussian colors must be in [0, 1]")
        if count and ((opacities < 0.0) | (opacities > 1.0)).any():
            raise ContractError("gaussian opacities must be in [0, 1]")
        norms = np.linalg.norm(rotations, axis=1)
        if count and not np.allclose(norms, 1.0, atol=1e-4):
            raise ContractError("gaussian quaternions must be normalized")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "rotations_xyzw", rotations)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "opacities", opacities)

    @property
    def count(self) -> int:
        return int(self.means.shape[0])


@dataclass(frozen=True)
class KeyframeSnapshot:
    """One mapped keyframe, ready for Rerun/JSONL logging."""

    frame_id: int
    keyframe_id: int
    sensor_time: float
    time_base: str
    input_rgb: np.ndarray
    input_depth: np.ndarray
    rendered_rgb: np.ndarray
    rendered_depth: np.ndarray
    rendered_opacity: Optional[np.ndarray]
    uncertainty: Optional[np.ndarray]
    estimated_c2w: np.ndarray
    gt_c2w: Optional[np.ndarray]
    gaussians: GaussianSnapshot
    valid_depth_ratio: float
    timings_ms: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, (int, np.integer)) or self.frame_id < 0:
            raise ContractError("frame_id must be a non-negative integer")
        if (
            not isinstance(self.keyframe_id, (int, np.integer))
            or self.keyframe_id < 0
        ):
            raise ContractError("keyframe_id must be a non-negative integer")
        object.__setattr__(self, "frame_id", int(self.frame_id))
        object.__setattr__(self, "keyframe_id", int(self.keyframe_id))
        object.__setattr__(
            self, "sensor_time", _finite(self.sensor_time, "sensor_time")
        )
        if self.time_base not in _TIME_BASES:
            raise ContractError(f"time_base must be one of {sorted(_TIME_BASES)}")

        input_rgb = np.asarray(self.input_rgb)
        rendered_rgb = np.asarray(self.rendered_rgb)
        if input_rgb.ndim != 3 or input_rgb.shape[2] != 3:
            raise ContractError("input_rgb must be [H, W, 3]")
        if rendered_rgb.shape != input_rgb.shape:
            raise ContractError("rendered_rgb must match input_rgb")
        if input_rgb.dtype != np.uint8 or rendered_rgb.dtype != np.uint8:
            raise ContractError("RGB images must be uint8")
        height, width = input_rgb.shape[:2]
        input_depth = _float_array(
            self.input_depth, (height, width), "input_depth"
        )
        rendered_depth = _float_array(
            self.rendered_depth, (height, width), "rendered_depth"
        )
        rendered_opacity = None
        if self.rendered_opacity is not None:
            rendered_opacity = _float_array(
                self.rendered_opacity,
                (height, width),
                "rendered_opacity",
            )
        uncertainty = None
        if self.uncertainty is not None:
            uncertainty = np.asarray(self.uncertainty, dtype=np.float32)
            if uncertainty.ndim != 2 or not np.isfinite(uncertainty).all():
                raise ContractError("uncertainty must be a finite 2D array")

        ratio = _finite(self.valid_depth_ratio, "valid_depth_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ContractError("valid_depth_ratio must be in [0, 1]")
        timings = {}
        for name, value in self.timings_ms.items():
            value = _finite(value, f"timings_ms[{name}]")
            if value < 0.0:
                raise ContractError("timings must be non-negative")
            timings[str(name)] = value

        object.__setattr__(self, "input_rgb", input_rgb)
        object.__setattr__(self, "rendered_rgb", rendered_rgb)
        object.__setattr__(self, "input_depth", input_depth)
        object.__setattr__(self, "rendered_depth", rendered_depth)
        object.__setattr__(self, "rendered_opacity", rendered_opacity)
        object.__setattr__(self, "uncertainty", uncertainty)
        object.__setattr__(
            self,
            "estimated_c2w",
            _validate_se3(self.estimated_c2w, "estimated_c2w"),
        )
        if self.gt_c2w is not None:
            object.__setattr__(
                self, "gt_c2w", _validate_se3(self.gt_c2w, "gt_c2w")
            )
        if not isinstance(self.gaussians, GaussianSnapshot):
            raise ContractError("gaussians must be a GaussianSnapshot")
        object.__setattr__(self, "valid_depth_ratio", ratio)
        object.__setattr__(self, "timings_ms", timings)
