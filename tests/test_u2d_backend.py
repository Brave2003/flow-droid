import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from src.flow_droid.mapping.u2d_backend import U2DBackend
from src.flow_droid.mapping.u2d_flow import FlowEstimator


class BackendTests(unittest.TestCase):
    def test_missing_weights_fail_before_network_allocation(self):
        with self.assertRaises(FileNotFoundError):
            FlowEstimator('/nonexistent/u2d-raft.pth', device='cpu')


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA rasterizer required')
class GPUBackendTests(unittest.TestCase):
    def test_real_raft_inference_is_finite_at_input_resolution(self):
        if not Path('pretrained/raft-things.pth').is_file():
            self.skipTest('real RAFT weights unavailable')
        network = FlowEstimator('pretrained/raft-things.pth', 'cuda', iterations=2)
        rgb = torch.rand(3, 128, 160, device='cuda')
        flow = network(rgb, rgb)
        self.assertEqual(tuple(flow.shape), (2, 128, 160))
        self.assertTrue(bool(torch.isfinite(flow).all()))

    def test_real_raft_construction_preserves_static_rng(self):
        if not Path('pretrained/raft-things.pth').is_file():
            self.skipTest('real RAFT weights unavailable')
        before = torch.get_rng_state().clone()
        network = FlowEstimator('pretrained/raft-things.pth', 'cuda', iterations=2)
        torch.testing.assert_close(torch.get_rng_state(), before)

    def test_ownership_dilation_does_not_cross_depth_edge(self):
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=1), 'cuda', directory,
                                 flow_estimator=lambda a, b: torch.zeros(2, 16, 16, device='cuda'))
            backend.cloud.begin_frame(0, 0.)
            backend.cloud.append(torch.tensor([[0., 0., 1.]], device='cuda'),
                                 torch.ones(1, 3, device='cuda')*.5,
                                 torch.ones(1, 3, device='cuda')*.03, frame=0, anchor=0)
            depth = torch.full((16, 16), 2., device='cuda')
            depth[8, 8] = 1.
            owned = backend.owned_pixels(camera(), depth, 0)
            self.assertTrue(bool(owned[8, 8]))
            self.assertFalse(bool(owned[8, 9]))

    def test_prepare_moves_ownership_before_static_birth_when_u_drops(self):
        from test_u2d_rendering import camera, static_model
        with tempfile.TemporaryDirectory() as directory:
            class Flow:
                calls = 0
                def __call__(self, a, b):
                    value = torch.zeros(2, 16, 16, device='cuda')
                    value[0] = 4 if self.calls % 2 == 0 else -4
                    self.calls += 1
                    return value
            backend = U2DBackend(dict(iterations=1, birth_stride=1, fourier_k=0),
                                 'cuda', directory, flow_estimator=Flow())
            view = camera()
            view.original_image = torch.zeros(3, 16, 16, device='cuda')
            view.exposure_a = torch.tensor(0., device='cuda')
            view.exposure_b = torch.tensor(0., device='cuda')
            depth = torch.ones(16, 16, device='cuda')
            high = torch.full_like(depth, .1)
            high[8, 8] = .9
            backend.prepare(0, 0., view, depth, high)
            backend.update(0, 0., view, depth, high, static_model())
            backend.prepare(1, .1, view, depth, torch.full_like(depth, .1))
            self.assertTrue(bool(backend.owned_pixels(view, depth, 1)[8, 12]))

    def test_camera_revision_corrects_observation_not_just_birth_anchor(self):
        from test_u2d_rendering import camera, static_model
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=1, birth_stride=1, fourier_k=0),
                                 'cuda', directory, flow_estimator=lambda a,b: torch.zeros(2,16,16,device='cuda'))
            view = camera()
            view.original_image = torch.zeros(3, 16, 16, device='cuda')
            view.exposure_a = torch.tensor(0., device='cuda')
            view.exposure_b = torch.tensor(0., device='cuda')
            depth = torch.ones(16,16,device='cuda')
            u = torch.full_like(depth, .1)
            u[8,8] = .9
            backend.update(0, 0., view, depth, u, static_model())
            backend.update(1, .1, view, depth, u, static_model())
            from src.flow_droid.mapping.u2d_geometry import project
            before = project(backend.cloud.state(1)['xyz'], view)[0].detach().clone()
            revised = camera()
            revised.T[0] = .2
            revised.exposure_a, revised.exposure_b = view.exposure_a, view.exposure_b
            backend.revise_camera(1, revised)
            after = project(backend.cloud.state(1)['xyz'], revised)[0]
            torch.testing.assert_close(after, before, atol=1e-4, rtol=0)

    def test_repeated_view_reuses_points_and_does_not_erase_dynamic_history(self):
        from test_u2d_rendering import camera, static_model
        def zero_flow(a, b):
            return torch.zeros(2, *a.shape[-2:], device=a.device)
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=2, max_points=100, birth_stride=2,
                                     max_birth=100, fourier_k=0), 'cuda', directory,
                                 flow_estimator=zero_flow)
            view = camera()
            view.original_image = torch.zeros(3, 16, 16, device='cuda')
            view.original_image[0] = 1
            view.exposure_a = torch.nn.Parameter(torch.tensor(0., device='cuda'))
            view.exposure_b = torch.nn.Parameter(torch.tensor(0., device='cuda'))
            depth = torch.ones(16, 16, device='cuda')
            u = torch.full_like(depth, .9)
            static = static_model()
            first = backend.update(0, 0., view, depth, u, static)
            count = len(backend.cloud)
            self.assertGreater(count, 0)
            second = backend.update(1, .1, view, depth, u, static)
            self.assertEqual(len(backend.cloud), count)
            self.assertGreater(second['pairs'], 0)
            self.assertGreater(second['flow_pixels'], 0)
            self.assertEqual(second['iterations'], 2)
            self.assertIsNone(static.get_xyz.grad)
            self.assertIsNone(view.exposure_a.grad)
            # High U has not suppressed the RGB-D training signal.
            self.assertGreater(first['rgb_loss'], 0.)
            self.assertTrue(Path(directory, 'dynamic.jsonl').is_file())
            backend.save()
            self.assertTrue(Path(directory, 'dynamic_gaussians.pt').is_file())


if __name__ == '__main__':
    unittest.main()
