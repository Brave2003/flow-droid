import unittest
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import common_grid
from common_grid import transform_tum


class CommonGridTests(unittest.TestCase):
    def test_flow_droid_resize_and_crop_match(self):
        h, w = 480, 640
        rgb = np.arange(h * w * 3, dtype=np.uint32).reshape(h, w, 3).astype(np.uint8)
        target = rgb.astype(np.float32) / 255
        depth = np.arange(h * w, dtype=np.float32).reshape(h, w)
        rendered, ground_truth, aligned_depth = transform_tum(target, target, depth)
        expected_rgb = cv2.resize(rgb, (528, 400), interpolation=cv2.INTER_LINEAR)[8:-8, 8:-8].astype(np.float32) / 255
        expected_depth = F.interpolate(torch.from_numpy(depth)[None, None], (400, 528), mode='nearest')[0, 0].numpy()[8:-8, 8:-8]
        np.testing.assert_array_equal(ground_truth, expected_rgb)
        np.testing.assert_array_equal(aligned_depth, expected_depth)
        self.assertEqual(rendered.shape, (384, 512, 3))
    def test_bonn_resize_matches_flow_droid_without_tum_crop(self):
        self.assertTrue(hasattr(common_grid, 'transform_bonn'), 'missing Bonn grid transform')
        h, w = 480, 640
        rgb = np.arange(h * w * 3, dtype=np.uint32).reshape(h, w, 3).astype(np.uint8)
        target = rgb.astype(np.float32) / 255
        depth = np.arange(h * w, dtype=np.float32).reshape(h, w)
        rendered, ground_truth, aligned_depth = common_grid.transform_bonn(target, target, depth)
        expected_rgb = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        expected_depth = F.interpolate(torch.from_numpy(depth)[None, None], (384, 512), mode='nearest')[0, 0].numpy()
        np.testing.assert_array_equal(ground_truth, expected_rgb)
        np.testing.assert_array_equal(aligned_depth, expected_depth)
        self.assertEqual(rendered.shape, (384, 512, 3))


    def test_wrong_native_grid_is_rejected(self):
        rgb = np.ones((10, 10, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            transform_tum(rgb, rgb, np.ones((10, 10), dtype=np.float32))


if __name__ == '__main__':
    unittest.main()
