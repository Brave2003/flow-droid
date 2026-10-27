import tempfile
import unittest

import torch

from src.flow_droid.mapping.u2d_model import DynamicCloud


class FlowObjectiveTests(unittest.TestCase):
    def test_reference_rgbd_full_image_mean_and_dynamic_emphasis(self):
        from src.flow_droid.mapping.u2d_objective import mapping_terms
        image = torch.zeros(3, 2, 2, requires_grad=True)
        rgb = torch.ones_like(image)
        depth = torch.zeros(1, 2, 2, requires_grad=True)
        measured = torch.ones(2, 2)*2
        candidate = torch.tensor([[True, False], [False, False]])
        first = mapping_terms(image, depth, rgb, measured, candidate, emphasize=True)
        second = mapping_terms(image, depth, rgb, measured, candidate, emphasize=False)
        self.assertAlmostEqual(float(first['rgb_loss']), .9*1.25, places=6)
        self.assertAlmostEqual(float(first['depth_loss']), .1*2*1.25, places=6)
        self.assertAlmostEqual(float(sum(second.values())), 1.1, places=6)

    def test_invalid_depth_does_not_poison_objective_or_gradients(self):
        from src.flow_droid.mapping.u2d_objective import mapping_terms, flow_term
        image = torch.zeros(3, 1, 2, requires_grad=True)
        depth = torch.zeros(1, 1, 2, requires_grad=True)
        terms = mapping_terms(image, depth, torch.ones_like(image),
                              torch.tensor([[2., float('nan')]]),
                              torch.ones(1, 2, dtype=torch.bool))
        sum(terms.values()).backward()
        self.assertTrue(bool(torch.isfinite(depth.grad).all()))
        predicted = torch.ones(2, 2, 4, requires_grad=True)
        mask = torch.zeros(2, 4, dtype=torch.bool)
        mask[0, 0] = True
        # Full image mean, rather than dividing by dynamic area.
        self.assertAlmostEqual(float(flow_term(predicted, torch.zeros_like(predicted), mask)), .125)


class FlowTopologyTests(unittest.TestCase):
    def test_oversized_high_gradient_parent_splits_before_size_pruning(self):
        for scale, radius, child_scale in ((.12, 1., .075), (.05, 21., .03125)):
            with self.subTest(scale=scale, radius=radius):
                model = DynamicCloud(device='cpu', max_points=8, fourier_k=0)
                model.begin_frame(0, 0.)
                model.append(torch.tensor([[0.,0.,1.]]), torch.ones(1,3)*.5,
                             torch.ones(1,3)*scale, frame=0, anchor=0)
                model.grad_sum[0] = 1
                model.grad_count[0] = 1
                model.max_radii[0] = radius
                rows, stats = model.densify_and_prune(.0002, .4, 1., 20.,
                                                     generator=torch.Generator().manual_seed(43))
                self.assertEqual(len(model), 2)
                self.assertEqual(stats['split'], 1)
                self.assertEqual(stats['pruned'], 0)
                torch.testing.assert_close(model.state(0)['scale'], torch.full((2,3), child_scale))

    def test_clone_split_prune_keep_all_time_columns_and_adam_aligned(self):
        model = DynamicCloud(device='cpu', max_points=8, fourier_k=2)
        model.begin_frame(0, 0.)
        model.append(torch.tensor([[0., 0., 1.], [1., 0., 1.], [2., 0., 1.]]),
                     torch.ones(3, 3)*.5, torch.tensor([[.005]*3, [.05]*3, [.005]*3]),
                     frame=0, anchor=0)
        model.begin_frame(1, 1.)
        model.state(1)['xyz'].sum().backward()
        model.optimizer.step()
        old = model.optimizer.state[model.offsets['1']]['exp_avg'][0].clone()
        with torch.no_grad():
            model.opacity[2] = -10
            model.grad_sum[:2] = 1
            model.grad_count[:2] = 1
        mapping, stats = model.densify_and_prune(.0002, .4, 1., 20.,
                                                generator=torch.Generator().manual_seed(43))
        self.assertEqual(stats, {'cloned': 1, 'split': 1, 'pruned': 1})
        self.assertEqual(len(model), 4)
        self.assertEqual(len(set(model.ids.tolist())), 4)
        torch.testing.assert_close(model.optimizer.state[model.offsets['1']]['exp_avg'][0], old)
        torch.testing.assert_close(model.optimizer.state[model.offsets['1']]['exp_avg'][1:], torch.zeros(3, 3))
        torch.testing.assert_close(model.offsets['0'], torch.zeros(4, 3))
        self.assertEqual(len(mapping), 4)
        self.assertEqual(len(model.state(0)['opacity']), 4)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA rasterizer required')
class FlowWindowTests(unittest.TestCase):
    def test_native_historical_exposure_updates_reach_dynamic_window(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from src.mapper import Mapper
        from src.flow_droid.mapping.u2d_backend import U2DBackend
        from test_u2d_rendering import camera, static_model
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=2, init_iterations=2, max_birth=4,
                                     save_images=False), 'cuda', directory,
                                 flow_estimator=lambda a,b: torch.zeros(2,16,16,device='cuda'))
            mapper = Mapper.__new__(Mapper)
            mapper.u2d, mapper.gaussians = backend, static_model()
            mapper._sensor_time = lambda frame: (frame*.1, 'seconds')
            mapper.video = SimpleNamespace(get_lock=nullcontext,
                uncertainties=torch.ones(2,16,16,device='cuda')*.9)
            mapper.printer = SimpleNamespace(print=lambda *args: None)
            mapper.cameras = {}
            for frame in range(2):
                view = camera()
                view._u2d_frame_id = frame
                view._u2d_raw_depth = torch.ones(16,16,device='cuda')
                view.original_image = torch.ones(3,16,16,device='cuda')*.5
                view.exposure_a = torch.nn.Parameter(torch.tensor(0.,device='cuda'))
                view.exposure_b = torch.nn.Parameter(torch.tensor(0.,device='cuda'))
                mapper.cameras[frame] = view
                if frame:
                    with torch.no_grad():
                        mapper.cameras[0].exposure_a.fill_(.2)
                        mapper.cameras[0].exposure_b.fill_(.1)
                mapper._update_dynamic(frame)
            self.assertAlmostEqual(float(backend.cameras[0].exposure_a), .2, places=6)
            self.assertAlmostEqual(float(backend.cameras[0].exposure_b), .1, places=6)
            self.assertIsNone(mapper.cameras[0].exposure_a.grad)

    def test_flow4d_flow_is_raw_alpha_composited_and_static_occludes(self):
        from test_u2d_rendering import camera, static_model
        from src.flow_droid.rendering.u2d_renderer import render_motion
        cloud = DynamicCloud(device='cuda', fourier_k=0)
        cloud.begin_frame(0, 0.)
        cloud.append(torch.tensor([[0.,0.,1.]], device='cuda'), torch.ones(1,3,device='cuda')*.5,
                     torch.ones(1,3,device='cuda')*.03, frame=0, anchor=0)
        cloud.begin_frame(1, .1)
        with torch.no_grad():
            cloud.offsets['1'][0,0] = .05
        result = render_motion(camera(), camera(), cloud, 0, 1, torch.zeros(3,device='cuda'), flow4d=True)
        self.assertAlmostEqual(float(result['flow'][0,8,8]), .125*float(result['opacity'][0,8,8]), places=5)
        foreground = static_model()
        with torch.no_grad():
            foreground.get_xyz[0,2] = .5
        occluded = render_motion(camera(), camera(), cloud, 0, 1, torch.zeros(3,device='cuda'),
                                 static=foreground, flow4d=True)
        self.assertLess(float(occluded['flow'][0,8,8]), float(result['flow'][0,8,8]))

    def test_scheduled_topology_remaps_support_and_preserves_finite_training(self):
        from src.flow_droid.mapping.u2d_backend import U2DBackend
        from test_u2d_rendering import camera, static_model
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=4, init_iterations=3, max_birth=8,
                                     gaussian_update_every=2, gaussian_update_offset=1,
                                     densify_grad_threshold=0., size_threshold=0.,
                                     min_opacity=.001, save_images=False), 'cuda', directory,
                                 flow_estimator=lambda a,b: torch.zeros(2,16,16,device='cuda'))
            view = camera()
            view.exposure_a = torch.tensor(0.,device='cuda')
            view.exposure_b = torch.tensor(0.,device='cuda')
            view.original_image = torch.ones(3,16,16,device='cuda')*.5
            depth = torch.ones(16,16,device='cuda')
            first = backend.update(0, 0., view, depth, depth*.9, static_model())
            self.assertEqual(first['iterations'], 3)
            self.assertEqual(first['flow_iterations'], 0)
            second = backend.update(1, .1, view, depth, depth*.9, static_model())
            self.assertEqual(second['iterations'], 4)
            self.assertGreater(sum(second['topology'].values()), 0)
            for support in backend.support.values():
                self.assertEqual(len(support), len(backend.cloud))
            self.assertTrue(bool(torch.isfinite(backend.cloud.state(1)['xyz']).all()))

    def test_window_and_history_optimize_old_offsets_without_touching_native_rng(self):
        from src.flow_droid.mapping.u2d_backend import U2DBackend
        from test_u2d_rendering import camera, static_model
        with tempfile.TemporaryDirectory() as directory:
            backend = U2DBackend(dict(iterations=2, init_iterations=2, window_size=3,
                                     max_birth=4, birth_stride=1, fourier_k=0,
                                     save_images=True), 'cuda', directory,
                                 flow_estimator=lambda a,b: torch.zeros(2,16,16,device='cuda'))
            view = camera()
            view.exposure_a = torch.tensor(0., device='cuda')
            view.exposure_b = torch.tensor(0., device='cuda')
            depth = torch.ones(16,16,device='cuda')
            uncertainty = torch.ones_like(depth)*.9
            before = torch.get_rng_state().clone()
            for frame in range(5):
                view.original_image = torch.ones(3,16,16,device='cuda')*(.3+.1*frame)
                result = backend.update(frame, frame*.1, view, depth, uncertainty, static_model())
            torch.testing.assert_close(torch.get_rng_state(), before)
            self.assertEqual(result['window_frames'], [4, 3, 2])
            self.assertEqual(set(result['history_frames']), {0, 1})
            self.assertEqual(result['flow_iterations'], 1)
            self.assertEqual(result['rgbd_iterations'], 2)
            self.assertGreater(result['flow_pixels'], 0)
            for frame in range(5):
                self.assertIsNotNone(backend.cloud.offsets[str(frame)].grad)
            self.assertEqual(backend.observations[0]['rgb'].device.type, 'cpu')
            self.assertTrue((backend.output/'renders/000004_joint.png').is_file())
