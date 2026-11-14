import unittest
import numpy as np

from common_ate import canonicalize_monogs_bonn, validate_frame_timestamps
from metrics import ate_se3


class CommonATEProtocolTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.tile(np.eye(4), (4, 1, 1))
        self.poses[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.initial = np.eye(4)
        self.initial[:3, :3] *= 1.07
        self.initial[:3, 3] = [1.0, -2.0, 3.0]
        self.raw_estimates = self.initial @ self.poses

    def test_monogs_removes_only_verified_initial_affine_factor(self):
        canonical = canonicalize_monogs_bonn(self.raw_estimates, self.initial)
        np.testing.assert_allclose(canonical, self.poses, atol=1e-12)
        self.assertLess(ate_se3(canonical[:, :3, 3], self.poses[:, :3, 3]), 1e-12)
        self.assertGreater(ate_se3(self.raw_estimates[:, :3, 3], self.poses[:, :3, 3]), 0.01)

    def test_rejects_different_initial_reference(self):
        with self.assertRaisesRegex(ValueError, 'initial'):
            canonicalize_monogs_bonn(self.raw_estimates, np.eye(4))

    def test_rejects_nonrigid_recovered_trajectory(self):
        invalid = self.raw_estimates.copy()
        invalid[1, 0, 0] *= 1.1
        with self.assertRaisesRegex(ValueError, 'rigid'):
            canonicalize_monogs_bonn(invalid, self.initial)

    def test_frame_timestamp_order_must_match(self):
        validate_frame_timestamps([1., 2., 3.], [1., 2., 3.])
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            validate_frame_timestamps([1., 2., 3.], [1., 3., 2.])
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            validate_frame_timestamps([1., 2., 3.], [1., 2.])


if __name__ == '__main__':
    unittest.main()
