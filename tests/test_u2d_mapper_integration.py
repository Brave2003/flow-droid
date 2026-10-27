import unittest
from types import SimpleNamespace
import numpy as np
import torch

from src.mapper import Mapper


class IntegrationTests(unittest.TestCase):
    def test_disabled_dynamic_filter_is_exact_native_path(self):
        mapper = Mapper.__new__(Mapper)
        mapper.u2d = None
        depth = np.ones((4, 4), np.float32)
        self.assertIs(mapper._dynamic_static_depth(SimpleNamespace(), depth), depth)

    def test_render_selection_cannot_silently_return_wrong_mode(self):
        mapper = Mapper.__new__(Mapper)
        mapper.u2d = None
        with self.assertRaises(ValueError):
            mapper.render_reconstruction(0, mode='typo')
        with self.assertRaises(ValueError):
            mapper.render_reconstruction(0, mode='dynamic')

    def test_original_sensor_depth_is_not_replaced_by_filtered_estimate(self):
        class Reader:
            def __getitem__(self, index):
                return index, torch.zeros(1, 3, 4, 4), torch.ones(4, 4), torch.eye(4)
        mapper = Mapper.__new__(Mapper)
        mapper.u2d = object()
        mapper.device = torch.device('cpu')
        mapper.frame_reader = Reader()
        view = SimpleNamespace(depth=np.zeros((4, 4), np.float32))
        mapper._prepare_dynamic_frame(view, 3)
        self.assertEqual(float(view._u2d_raw_depth.sum()), 16.)
        self.assertEqual(float(view.depth.sum()), 0.)
        self.assertEqual(view._u2d_frame_id, 3)


if __name__ == '__main__':
    unittest.main()
