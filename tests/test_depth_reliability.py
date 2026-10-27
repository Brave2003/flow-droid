import unittest

import torch


class DepthReliabilityTests(unittest.TestCase):
    def test_reliable_depth_keeps_smooth_surfaces_without_smoothing_their_values(self):
        from src.flow_droid.tracking.depth_prior import reliable_depth_prior
        depth = torch.ones(8,8)*2 + torch.arange(8)[None]*.001
        torch.testing.assert_close(reliable_depth_prior(depth),depth)

    def test_reliable_depth_excludes_edges_holes_and_invalid_values(self):
        from src.flow_droid.tracking.depth_prior import reliable_depth_prior
        depth = torch.ones(8,8)*2
        depth[:,4:] = 3
        depth[1,1] = 0
        depth[6,6] = float('nan')
        result = reliable_depth_prior(depth)
        self.assertTrue(bool((result[:,3:5]==0).all()))
        self.assertTrue(bool((result[:3,:3]==0).all()))
        self.assertTrue(bool((result[5:,5:]==0).all()))
        self.assertEqual(float(result[4,1]),2.)
        self.assertEqual(float(result[1,6]),3.)
        self.assertTrue(bool(result.isfinite().all()))
        self.assertTrue(torch.isnan(depth[6,6]))

    def test_filter_requires_sensor_input_and_known_policy(self):
        from src.flow_droid.mapping.u2d_runtime import validate_config
        for policy in ['edges','unknown']:
            with self.assertRaises(ValueError):
                validate_config({'tracking':{'sensor_depth_filter':policy},'mapping':{'enable':False}})


if __name__ == '__main__':
    unittest.main()
