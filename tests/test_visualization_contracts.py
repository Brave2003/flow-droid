"""Contracts and alignment for the read-only DROID-W scene visualizer."""

import unittest

import numpy as np

from src.flow_droid.visualization.alignment import align_gt_to_estimate
from src.flow_droid.visualization.contracts import (
    ContractError,
    GaussianSnapshot,
    KeyframeSnapshot,
)


def pose(x=0.0, y=0.0, z=0.0):
    c2w = np.eye(4)
    c2w[:3, 3] = [x, y, z]
    return c2w


def gaussians(count=2):
    return GaussianSnapshot(
        means=np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.5]][:count]),
        scales=np.full((count, 3), 0.02, dtype=np.float32),
        rotations_xyzw=np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (count, 1)
        ),
        colors=np.tile(
            np.array([0.8, 0.2, 0.1], dtype=np.float32), (count, 1)
        ),
        opacities=np.full((count,), 0.9, dtype=np.float32),
    )


def snapshot(frame_id=0, *, gt=True, uncertainty=True):
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.full((4, 5), 1.5, dtype=np.float32)
    return KeyframeSnapshot(
        frame_id=frame_id,
        keyframe_id=frame_id,
        sensor_time=100.0 + frame_id,
        time_base="seconds",
        input_rgb=image,
        input_depth=depth,
        rendered_rgb=image.copy(),
        rendered_depth=depth.copy(),
        rendered_opacity=np.ones((4, 5), dtype=np.float32),
        uncertainty=np.ones((2, 3), dtype=np.float32) if uncertainty else None,
        estimated_c2w=pose(0.1 * frame_id),
        gt_c2w=pose(0.2 * frame_id) if gt else None,
        gaussians=gaussians(),
        valid_depth_ratio=1.0,
        timings_ms={"snapshot": 1.0, "render": 2.0},
    )


class ContractTests(unittest.TestCase):
    def test_valid_snapshot(self):
        item = snapshot()
        self.assertEqual(item.input_rgb.shape, (4, 5, 3))
        self.assertEqual(item.gaussians.count, 2)

    def test_rejects_rgb_depth_shape_mismatch(self):
        with self.assertRaises(ContractError):
            KeyframeSnapshot(
                frame_id=0,
                keyframe_id=0,
                sensor_time=0.0,
                time_base="seconds",
                input_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
                input_depth=np.zeros((4, 6), dtype=np.float32),
                rendered_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
                rendered_depth=np.zeros((4, 5), dtype=np.float32),
                rendered_opacity=np.ones((4, 5), dtype=np.float32),
                uncertainty=None,
                estimated_c2w=np.eye(4),
                gt_c2w=None,
                gaussians=gaussians(),
                valid_depth_ratio=1.0,
                timings_ms={},
            )

    def test_rejects_non_se3_pose(self):
        with self.assertRaises(ContractError):
            KeyframeSnapshot(
                frame_id=0,
                keyframe_id=0,
                sensor_time=0.0,
                time_base="seconds",
                input_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
                input_depth=np.ones((4, 5), dtype=np.float32),
                rendered_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
                rendered_depth=np.ones((4, 5), dtype=np.float32),
                rendered_opacity=np.ones((4, 5), dtype=np.float32),
                uncertainty=None,
                estimated_c2w=np.diag([2.0, 1.0, 1.0, 1.0]),
                gt_c2w=None,
                gaussians=gaussians(),
                valid_depth_ratio=1.0,
                timings_ms={},
            )

    def test_rejects_negative_gaussian_scale(self):
        with self.assertRaises(ContractError):
            GaussianSnapshot(
                means=np.zeros((1, 3)),
                scales=np.array([[-1.0, 1.0, 1.0]]),
                rotations_xyzw=np.array([[0, 0, 0, 1.0]]),
                colors=np.zeros((1, 3)),
                opacities=np.ones(1),
            )


class AlignmentTests(unittest.TestCase):
    def test_identity_pair_is_identity(self):
        transform = align_gt_to_estimate(pose(), pose())
        np.testing.assert_allclose(transform, np.eye(4), atol=1e-8)

    def test_maps_gt_pose_to_estimate(self):
        gt = pose(1.0, 2.0, 3.0)
        est = pose(4.0, 6.0, 3.0)
        transform = align_gt_to_estimate(gt, est)
        np.testing.assert_allclose(
            transform @ gt, est, atol=1e-8
        )


if __name__ == "__main__":
    unittest.main()
