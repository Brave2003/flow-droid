import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.flow_droid.mapping.reference.gaussian_model import GaussianModel
from src.flow_droid.mapping.reference.mapping import ReferenceMapping


class FlowOffsetTests(unittest.TestCase):
    def make_backend(self, xyz):
        previous = torch.nn.Parameter(torch.full_like(xyz, .25))
        gaussians = SimpleNamespace(
            get_xyz=xyz, _xyz=xyz, dygs=torch.ones(len(xyz), dtype=torch.bool),
            kf_list=[0, 1], _delta_xyz=torch.nn.ParameterList([previous]),
            optimizer=torch.optim.Adam([{'params': previous, 'name': 'delta_xyz_0'}]),
            training_args=SimpleNamespace(position_lr_init=.01), spatial_lr_scale=1.)
        gaussians.get_delta_xyz = lambda index: gaussians._delta_xyz[index]
        gaussians.update_delta_xyz = lambda *args, **kwargs: GaussianModel.update_delta_xyz(gaussians, *args, **kwargs)
        previous.grad = torch.zeros_like(previous)
        gaussians.optimizer.step()
        backend = ReferenceMapping()
        backend.gaussians = gaussians
        backend.save_results = False
        backend.use_knn = False
        backend.fill_depth_holes_with_motion_nn_np = lambda depth, *args: depth
        backend.rgbd2pcd = lambda **kwargs: (torch.tensor([[.1, .25, .25]]), torch.tensor([True]))
        view = SimpleNamespace(uid=1, depth=np.ones((1, 1), dtype=np.float32),
                               motion_mask=torch.ones((1, 1), dtype=torch.bool),
                               w2c=torch.eye(4), intrinsic=torch.eye(3))
        old = SimpleNamespace(uid=0, depth=np.ones((1, 1), dtype=np.float32),
                              motion_mask=torch.ones((1, 1), dtype=torch.bool),
                              full_proj_transform=torch.eye(4))
        return backend, view, old

    def assert_copy_initialized(self, backend):
        gaussians = backend.gaussians
        self.assertEqual(len(gaussians._delta_xyz), 2)
        torch.testing.assert_close(gaussians._delta_xyz[1], gaussians._delta_xyz[0])
        self.assertEqual(gaussians._delta_xyz[1].shape, gaussians._xyz.shape)
        self.assertIs(gaussians.optimizer.param_groups[-1]['params'][0], gaussians._delta_xyz[1])
        self.assertEqual(gaussians.optimizer.param_groups[-1]['name'], 'delta_xyz_1')
        self.assertIn('exp_avg', gaussians.optimizer.state[gaussians._delta_xyz[0]])

    def test_no_dynamic_points_initializes_empty_offset(self):
        backend, view, old = self.make_backend(torch.empty((0, 3)))
        backend.apply_flow_offset(torch.zeros(1, 1, 2), view, old)
        self.assert_copy_initialized(backend)

    def test_no_finite_projection_copies_previous_offset(self):
        backend, view, old = self.make_backend(torch.tensor([[float('nan'), 0., 0.]]))
        backend.apply_flow_offset(torch.zeros(1, 1, 2), view, old)
        self.assert_copy_initialized(backend)

    def test_no_depth_consistent_projection_copies_previous_offset(self):
        backend, view, old = self.make_backend(torch.tensor([[0., 0., 0.]]))
        old.depth[:] = 10.
        backend.apply_flow_offset(torch.zeros(1, 1, 2), view, old)
        self.assert_copy_initialized(backend)

    def test_nonempty_projection_applies_deformation(self):
        backend, view, old = self.make_backend(torch.tensor([[0., 0., 0.]]))
        original_arange = torch.arange
        with patch('torch.arange', side_effect=lambda *args, **kwargs: original_arange(*args)):
            backend.apply_flow_offset(torch.zeros(1, 1, 2), view, old)
        self.assertEqual(len(backend.gaussians._delta_xyz), 2)
        self.assertEqual(backend.gaussians._delta_xyz[1].shape, (1, 3))
        torch.testing.assert_close(backend.gaussians._delta_xyz[1], torch.tensor([[.1, .25, .25]]))
        self.assertIs(backend.gaussians.optimizer.param_groups[-1]['params'][0], backend.gaussians._delta_xyz[1])

    def test_multiple_candidates_filter_only_inconsistent_depth(self):
        backend, view, old = self.make_backend(torch.tensor([[0., 0., 0.], [0., 0., 1.]]))
        old.full_proj_transform[2, 3] = 1.
        old.full_proj_transform[3, 3] = 0.
        old.depth[:] = .25
        calls = []
        backend.gaussians.update_delta_xyz = lambda *args, **kwargs: calls.append((args, kwargs))
        backend.apply_flow_offset(torch.zeros(1, 1, 2), view, old)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0][0][2], torch.tensor([[-.15, 0., 0.]]))
        torch.testing.assert_close(calls[0][0][3], torch.tensor([0]))


if __name__ == '__main__':
    unittest.main()
