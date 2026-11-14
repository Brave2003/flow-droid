import unittest
import numpy as np
from metrics import psnr_pair, ate_se3


class MetricTests(unittest.TestCase):
    def test_valid_psnr_ignores_invalid_depth_and_zero_reference_channels(self):
        target = np.array([[[0.5, 0.5, 0.0], [0.5, 0.5, 0.5]]])
        pred = np.array([[[0.4, 0.4, 1.0], [0.0, 0.0, 0.0]]])
        valid, full = psnr_pair(pred, target, np.array([[1.0, 0.0]]))
        self.assertAlmostEqual(valid, 20.0)
        self.assertAlmostEqual(full, -10 * np.log10((0.01 + 0.01 + 1 + 0.75) / 6))

    def test_missing_valid_depth_reports_none(self):
        valid, full = psnr_pair(np.ones((1, 1, 3)), np.ones((1, 1, 3)), np.zeros((1, 1)))
        self.assertIsNone(valid)
        self.assertEqual(full, 120.0)

    def test_se3_alignment_removes_rigid_transform_not_scale(self):
        xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        R = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        ref = xyz @ R.T + [3, 2, 1]
        self.assertLess(ate_se3(xyz, ref), 1e-12)
        self.assertGreater(ate_se3(xyz * 2, ref), 0.1)


if __name__ == '__main__':
    unittest.main()
