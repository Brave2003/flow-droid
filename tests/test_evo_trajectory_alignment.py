"""CPU regressions for native evo alignment.

Uses the complete real evaluation module and real evo. No renderer, dataset
reader, GUI, CUDA device/context, AST extraction, or dependency mocks are used.
Native KF/full callers intentionally fit Sim(3); the paired evaluator remains
SE(3) with scale fixed to one.
"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from evo.core.trajectory import PoseTrajectory3D, align_trajectory

from src.utils import eval_traj
from src.flow_droid.evaluation.trajectory import evaluate_poses


def transformed_poses(scale=1.0):
    """Noncoplanar points and a known noncommuting rotation/translation."""
    reference = np.tile(np.eye(4), (6, 1, 1))
    reference[:, :3, 3] = [[0, 0, 0], [1, .1, 0], [.4, 1, .3],
                           [-.2, .6, 1], [.9, -.4, .7], [.2, .7, -.3]]
    z90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
    x60 = np.array([[1, 0, 0], [0, .5, -np.sqrt(3) / 2],
                   [0, np.sqrt(3) / 2, .5]])
    rotation = z90 @ x60
    translation = np.array([.4, -.7, .2])
    estimate = reference.copy()
    estimate[:, :3, :3] = rotation @ reference[:, :3, :3]
    estimate[:, :3, 3] = scale * (reference[:, :3, 3] @ rotation.T) + translation
    return reference, estimate, rotation, translation


def trajectory(poses):
    return PoseTrajectory3D(poses_se3=poses, timestamps=np.arange(len(poses), dtype=float))


class EvoTrajectoryAlignmentTests(unittest.TestCase):
    def assert_poses_equal(self, actual, expected):
        np.testing.assert_allclose(actual.positions_xyz, expected[:, :3, 3], rtol=0, atol=2e-12)
        np.testing.assert_allclose(np.asarray(actual.poses_se3)[:, :3, :3],
                                   expected[:, :3, :3], rtol=0, atol=2e-12)

    def assert_inverse_similarity(self, rotation, translation, scale,
                                  original_rotation, original_translation, original_scale):
        np.testing.assert_allclose(rotation, original_rotation.T, rtol=0, atol=2e-12)
        np.testing.assert_allclose(translation, -original_rotation.T @ original_translation / original_scale,
                                   rtol=0, atol=2e-12)
        self.assertAlmostEqual(scale, 1 / original_scale, places=12)

    def helper_result(self, estimate, reference, correct_scale):
        result = eval_traj._align_evo_trajectory(estimate, reference, correct_scale=correct_scale)
        self.assertEqual(len(result), 4, 'wrapper must return the aligned trajectory and (R, t, scale)')
        aligned, rotation, translation, scale = result
        self.assertIsInstance(aligned, PoseTrajectory3D)
        return aligned, rotation, translation, scale

    def test_real_evo_aligned_copy_is_not_an_inplace_update(self):
        reference, estimate, _, _ = transformed_poses(2.5)
        source, target = trajectory(estimate), trajectory(reference)
        aligned, _, _, _ = align_trajectory(source, target, correct_scale=True, return_parameters=True)
        self.assertIsNot(aligned, source)
        self.assert_poses_equal(aligned, reference)
        self.assert_poses_equal(source, estimate)

    def test_helper_se3_recovers_known_rigid_inverse(self):
        reference, estimate, rotation, translation = transformed_poses()
        aligned, r, t, scale = self.helper_result(trajectory(estimate), trajectory(reference), False)
        self.assert_inverse_similarity(r, t, scale, rotation, translation, 1.)
        self.assert_poses_equal(aligned, reference)

    def test_helper_sim3_recovers_known_scale_2_5_inverse(self):
        reference, estimate, rotation, translation = transformed_poses(2.5)
        aligned, r, t, scale = self.helper_result(trajectory(estimate), trajectory(reference), True)
        self.assert_inverse_similarity(r, t, scale, rotation, translation, 2.5)
        self.assert_poses_equal(aligned, reference)

    def test_helper_se3_preserves_scale_error_with_known_nonzero_residual(self):
        reference, estimate, rotation, translation = transformed_poses(2.5)
        aligned, r, t, scale = self.helper_result(trajectory(estimate), trajectory(reference), False)
        center = reference[:, :3, 3].mean(axis=0)
        self.assertAlmostEqual(scale, 1., places=12)
        np.testing.assert_allclose(r, rotation.T, rtol=0, atol=2e-12)
        np.testing.assert_allclose(t, (1 - 2.5) * center - rotation.T @ translation,
                                   rtol=0, atol=2e-12)
        expected_positions = center + 2.5 * (reference[:, :3, 3] - center)
        np.testing.assert_allclose(aligned.positions_xyz, expected_positions, rtol=0, atol=2e-12)
        expected_rmse = 1.5 * np.sqrt(np.mean(np.sum((reference[:, :3, 3] - center) ** 2, axis=1)))
        actual_rmse = np.sqrt(np.mean(np.sum((aligned.positions_xyz - reference[:, :3, 3]) ** 2, axis=1)))
        self.assertAlmostEqual(actual_rmse, expected_rmse, places=12)
        self.assertGreater(actual_rmse, .1)

    def test_full_caller_keeps_intended_sim3_and_consumes_aligned_copy(self):
        reference, estimate, rotation, translation = transformed_poses(2.5)
        r, t, scale, actual, target = eval_traj.align_full_traj(
            estimate, SimpleNamespace(poses=reference), printer=None)
        self.assert_inverse_similarity(r, t, scale, rotation, translation, 2.5)
        np.testing.assert_array_equal(actual.timestamps, np.arange(6, dtype=float))
        self.assert_poses_equal(actual, reference)
        self.assert_poses_equal(target, reference)

    def kf_result(self, return_full):
        reference, estimate, rotation, translation = transformed_poses(2.5)
        frame_ids = np.array([0, 2, 4, 5])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'video.npz'
            np.savez(path, timestamps=frame_ids.astype(float), poses=estimate[frame_ids])
            r, t, scale, actual, target = eval_traj.align_kf_traj(
                path, SimpleNamespace(poses=reference), return_full_est_traj=return_full, printer=None)
        self.assert_inverse_similarity(r, t, scale, rotation, translation, 2.5)
        np.testing.assert_array_equal(actual.timestamps, frame_ids)
        self.assert_poses_equal(actual, reference[frame_ids])
        self.assert_poses_equal(target, reference[frame_ids])

    def test_kf_default_consumes_aligned_copy_on_explicit_frame_ids(self):
        self.kf_result(return_full=False)

    def test_kf_full_branch_does_not_transform_the_estimate_twice(self):
        self.kf_result(return_full=True)

    def test_formal_se3_evaluator_remains_independent_and_never_fits_scale(self):
        reference, estimate, _, _ = transformed_poses(2.5)
        result = evaluate_poses(np.arange(6), estimate, reference)
        self.assertEqual(result['alignment']['type'], 'se3')
        self.assertEqual(result['alignment']['scale'], 1.)
        self.assertFalse(result['alignment']['scale_estimated'])
        centered = reference[:, :3, 3] - reference[:, :3, 3].mean(axis=0)
        expected_rmse = 1.5 * np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        self.assertAlmostEqual(result['ate']['rmse_m'], expected_rmse, places=12)
        self.assertGreater(result['ate']['rmse_m'], .1)


if __name__ == '__main__':
    unittest.main()
