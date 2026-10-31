"""CPU geometry/lifecycle tests; native rasterizer accuracy needs a GPU gate."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.flow_droid.mapping.flow4d_backend import Flow4DBackend, FlowCamera


def camera(uid=1):
    view = FlowCamera(backend=SimpleNamespace(device=torch.device('cpu')), uid=uid,
        projection_matrix=torch.eye(4), source_w2c=torch.eye(4),
        cam_rot_delta=torch.nn.Parameter(torch.zeros(3), requires_grad=False),
        cam_trans_delta=torch.nn.Parameter(torch.zeros(3), requires_grad=False),
        exposure_a=torch.nn.Parameter(torch.zeros(1)), exposure_b=torch.nn.Parameter(torch.zeros(1)),
        motion_mask=torch.ones(20, 20, dtype=torch.bool),
        original_image=torch.full((3, 20, 20), .5), depth=np.ones((20, 20), np.float32))
    view.update_RT(torch.eye(3), torch.zeros(3))
    return view


class CpuMap:
    def __init__(self):
        self.xyz = torch.nn.Parameter(torch.tensor([.2, .3]))
        self.offset = torch.nn.Parameter(torch.tensor([.4]))
        self.frozen = torch.nn.Parameter(torch.tensor([.6]), requires_grad=False)
        self.dygs = torch.tensor([False, True])
        self.optimizer = torch.optim.Adam([self.xyz, self.offset, self.frozen], lr=.01)
        self.xyz.square().sum().backward()
        self.optimizer.step()
        self.xyz.grad = torch.tensor([7., 8.])


def translated_render(view, model):
    # This boundary substitutes only the CUDA rasterizer: real SE(3), loss,
    # parameters, optimizer, masks and map freeze are exercised on CPU.
    displacement = view.T[0] + view.cam_trans_delta[0]
    zero_rotation = view.cam_rot_delta.sum() * 0
    image = (.5 + displacement - .012 + zero_rotation
             + model.xyz.sum() * 0 + model.offset.sum() * 0)
    return dict(render=image.expand(3, 20, 20), depth=torch.ones(1, 20, 20),
                opacity=torch.ones(1, 20, 20))


class PrebirthPoseTests(unittest.TestCase):
    def refine(self, view=None, model=None, renderer=None, iterations=15):
        from src.flow_droid.mapping.prebirth_pose import refine_prebirth_pose
        view, model = view or camera(), model or CpuMap()
        renderer = renderer or (lambda v: translated_render(v, model))
        return refine_prebirth_pose(view, model, renderer, iterations=iterations), view, model

    def test_pose_improves_with_map_optimizer_offsets_and_parameter_aliases_untouched(self):
        view, model = camera(), CpuMap()
        aliases = (view.cam_rot_delta, view.cam_trans_delta)
        before = [p.detach().clone() for group in model.optimizer.param_groups for p in group['params']]
        state = copy.deepcopy(model.optimizer.state_dict())
        gradient = model.xyz.grad.clone()
        flags = []
        def renderer(v):
            flags.append([p.requires_grad for g in model.optimizer.param_groups for p in g['params']])
            return translated_render(v, model)
        result, _, _ = self.refine(view, model, renderer)
        self.assertGreater(float(view.T[0]), .005)
        self.assertLess(result['objective_best'], result['objective_initial'])
        self.assertEqual(result['status'], 'optimized')
        self.assertEqual(result['support_pixels'], 400)
        self.assertTrue(all(not any(row) for row in flags))
        self.assertIs(view.cam_rot_delta, aliases[0])
        self.assertIs(view.cam_trans_delta, aliases[1])
        self.assertFalse(view.cam_trans_delta.requires_grad)
        self.assertEqual(float(view.cam_trans_delta.abs().sum()), 0.)
        self.assertEqual(float(view.cam_rot_delta.abs().sum()), 0.)
        torch.testing.assert_close(view.source_w2c, torch.eye(4))
        torch.testing.assert_close(model.xyz.grad, gradient)
        for old, group in zip(before, [p for g in model.optimizer.param_groups for p in g['params']]):
            torch.testing.assert_close(old, group, atol=0, rtol=0)
        for key, value in state['state'][0].items():
            torch.testing.assert_close(value, model.optimizer.state_dict()['state'][0][key])
        self.assertTrue(model.xyz.requires_grad)
        self.assertFalse(model.frozen.requires_grad)

    def test_missing_coverage_or_dynamic_observation_never_updates_camera(self):
        for mode in ('opacity', 'depth', 'rgb', 'dynamic'):
            view, model = camera(), CpuMap()
            if mode == 'dynamic':
                view.motion_mask.zero_()
            def renderer(v):
                package = translated_render(v, model)
                if mode == 'opacity': package['opacity'] *= .1
                if mode == 'depth': package['depth'] *= 2
                if mode == 'rgb': package['render'] = package['render'] * float('nan')
                return package
            with self.subTest(mode=mode):
                result, _, _ = self.refine(view, model, renderer)
                self.assertEqual(result['status'], 'fallback')
                self.assertEqual(result['fallback'], 'insufficient_static_support')
                self.assertEqual(result['updates'], 0)
                torch.testing.assert_close(view.w2c, torch.eye(4))

    def test_nonfinite_gradient_falls_back_and_restores_frozen_map(self):
        view, model = camera(), CpuMap()
        handles = []
        def renderer(v):
            if torch.is_grad_enabled() and not handles:
                handles.append(v.cam_trans_delta.register_hook(lambda g: g * float('nan')))
            return translated_render(v, model)
        result, _, _ = self.refine(view, model, renderer)
        for handle in handles: handle.remove()
        self.assertEqual(result['fallback'], 'nonfinite_camera_gradient')
        self.assertEqual(result['updates'], 0)
        torch.testing.assert_close(view.w2c, torch.eye(4))
        self.assertTrue(model.xyz.requires_grad)
        self.assertFalse(view.cam_trans_delta.requires_grad)

    def test_zero_budget_keeps_camera_and_never_calls_render(self):
        result, view, _ = self.refine(renderer=lambda _: self.fail('disabled render'), iterations=0)
        self.assertEqual(result['status'], 'disabled')
        self.assertEqual(result['render_calls'], 0)
        torch.testing.assert_close(view.w2c, torch.eye(4))

    def test_losing_static_support_rolls_back_unvalidated_camera_step(self):
        view, model = camera(), CpuMap()
        def renderer(v):
            package = translated_render(v, model)
            if float(v.T[0]) > 0:
                package['opacity'][:, :10] = .1
            return package
        result, _, _ = self.refine(view, model, renderer)
        self.assertEqual(result['fallback'], 'lost_static_support')
        self.assertLess(result['effective_support_pixels'], 256)
        self.assertEqual(result['updates'], 1)
        torch.testing.assert_close(view.w2c, torch.eye(4))

    def test_missing_native_camera_gradients_fall_back_without_map_gradients(self):
        view, model = camera(), CpuMap()
        def renderer(_):
            return dict(render=torch.full((3, 20, 20), .49),
                        depth=torch.ones(1, 20, 20), opacity=torch.ones(1, 20, 20))
        result, _, _ = self.refine(view, model, renderer)
        self.assertEqual(result['fallback'], 'missing_camera_gradient')
        self.assertEqual(result['updates'], 0)
        torch.testing.assert_close(view.w2c, torch.eye(4))
        torch.testing.assert_close(model.xyz.grad, torch.tensor([7., 8.]))

    def test_rotation_commit_does_not_alias_mutable_pose_or_parameters(self):
        from src.flow_droid.mapping.prebirth_pose import commit_camera_increment
        view = camera()
        aliases = (view.cam_rot_delta, view.cam_trans_delta)
        with torch.no_grad():
            view.cam_trans_delta[0] = .005
            view.cam_rot_delta[2] = .004
        accepted = commit_camera_increment(view, torch.eye(4))
        self.assertTrue(accepted)
        self.assertAlmostEqual(float(view.w2c[0, 1]), -.003999989, places=6)
        self.assertAlmostEqual(float(view.w2c[0, 3]), .004999987, places=6)
        self.assertIs(view.cam_rot_delta, aliases[0])
        self.assertIs(view.cam_trans_delta, aliases[1])
        self.assertEqual(float(view.cam_trans_delta.abs().sum()), 0.)
        self.assertEqual(float(view.cam_rot_delta.abs().sum()), 0.)
        pose = view.w2c.clone()
        with torch.no_grad(): aliases[0].fill_(1.)
        torch.testing.assert_close(view.w2c, pose)

    def test_total_source_relative_bounds_reject_camera_jump(self):
        from src.flow_droid.mapping.prebirth_pose import commit_camera_increment
        view = camera()
        view.update_RT(torch.eye(3), torch.tensor([.049, 0., 0.]))
        with torch.no_grad(): view.cam_trans_delta[0] = .005
        self.assertFalse(commit_camera_increment(view, torch.eye(4)))
        self.assertAlmostEqual(float(view.T[0]), .049, places=6)
        self.assertEqual(float(view.cam_trans_delta.abs().sum()), 0.)

    def test_source_revision_preserves_active_correction_and_is_idempotent(self):
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.device = torch.device('cpu')
        view = camera()
        view.update_RT(torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
                       torch.tensor([.01, 0., 0.]))
        backend.viewpoints = {1: view}
        revisions = []
        def apply(frame, pose):
            revisions.append(pose.clone())
            view.update_RT(pose[:3, :3], pose[:3, 3])
        backend.revise_pose = apply
        new_source = torch.eye(4); new_source[0, 3] = .2
        backend.revise_source_pose(1, new_source)
        expected = torch.tensor([[0., -1., 0., .01], [1., 0., 0., .2],
                                 [0., 0., 1., 0.], [0., 0., 0., 1.]])
        torch.testing.assert_close(view.w2c, expected)
        backend.revise_source_pose(1, new_source)
        self.assertEqual(len(revisions), 1)
        torch.testing.assert_close(view.source_w2c, new_source)

    def test_real_source_revision_rebases_birth_geometry_once_without_losing_correction(self):
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.device = torch.device('cpu')
        view = camera()
        view.fx = view.fy = 20.
        view.cx = view.cy = 10.
        view.image_width = view.image_height = 20
        view.update_RT(torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]),
                       torch.tensor([.01, 0., 0.]))
        backend.viewpoints = {1: view}
        xyz = torch.nn.Parameter(torch.tensor([[0., 0., 1.]]))
        rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]]))
        offset = torch.nn.Parameter(torch.empty(0, 3))
        backend.gaussians = SimpleNamespace(kf_list=[1], get_mapped_means3D=lambda frame: xyz,
            dygs=torch.tensor([False]), unique_kfIDs=torch.tensor([1]),
            _xyz=xyz, _rotation=rotation, _delta_xyz=[offset], use_gmm_rot=False,
            optimizer=torch.optim.Adam([xyz, rotation, offset], lr=.01))
        new_source = torch.eye(4); new_source[0, 3] = .2
        backend.revise_source_pose(1, new_source)
        torch.testing.assert_close(xyz, torch.tensor([[-.2, 0., 1.]]))
        self.assertAlmostEqual(float(view.T[0]), .01, places=6)
        self.assertAlmostEqual(float(view.T[1]), .2, places=6)
        self.assertEqual(view.geometry_version, 1)
        backend.revise_source_pose(1, new_source)
        torch.testing.assert_close(xyz, torch.tensor([[-.2, 0., 1.]]))
        self.assertEqual(view.geometry_version, 1)

    def test_backend_first_node_and_missing_static_map_are_journaled_without_render(self):
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.device = torch.device('cpu')
        backend.options = {'prebirth_pose_iterations': 15}
        backend.config = {'Training': {'lr': {'cam_rot_delta': .003, 'cam_trans_delta': .001}}}
        backend.work_stats = None
        backend.gaussians = CpuMap()
        backend.viewpoints = {}
        with tempfile.TemporaryDirectory() as directory:
            backend.output = Path(directory)
            with patch('src.flow_droid.mapping.flow4d_backend.render', side_effect=AssertionError('fallback render')):
                first = backend._prebirth_pose(camera(0), first=True)
                backend.viewpoints[0] = camera(0)
                backend.gaussians.dygs[:] = True
                unsupported = backend._prebirth_pose(camera(1), first=False)
            rows = [json.loads(row) for row in (backend.output / 'prebirth_pose.jsonl').read_text().splitlines()]
        self.assertEqual(first['fallback'], 'first_node_anchor')
        self.assertEqual(unsupported['fallback'], 'no_static_map')
        self.assertEqual([row['frame_id'] for row in rows], [0, 1])
        self.assertTrue(all(row['render_calls'] == 0 for row in rows))
        self.assertEqual(rows[1]['settings']['iterations'], 15)
        self.assertEqual(rows[1]['source_w2c_before'], rows[1]['source_w2c_after'])
        self.assertEqual(rows[1]['active_w2c_before'], rows[1]['active_w2c_after'])

    def test_backend_prebirth_precedes_motion_initialization_insertion_and_jointmap(self):
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.device, backend.options = torch.device('cpu'), {'prebirth_pose_iterations': 15}
        backend.work_stats = None
        backend.viewpoints = {0: camera(0)}
        backend.gaussians = SimpleNamespace(get_xyz=torch.ones(1, 3), dygs=torch.tensor([False]),
                                            pruning_events=[{'union_removed': {'static': 1, 'dynamic': 0}}])
        backend.pose_window, backend.persistent_exposure = 0, False
        backend.surface_birth = False
        backend.mapping_itr_num = 1
        view = camera(1)
        backend._camera = lambda *args: view
        events = []
        def prebirth(v, first):
            events.append('prebirth')
            self.assertNotIn(1, backend.viewpoints)
            v.update_RT(torch.eye(3), torch.tensor([.01, 0., 0.]))
            return {'status': 'optimized'}
        backend._prebirth_pose = prebirth
        backend._new_node = lambda v: events.append(('motion', float(v.T[0])))
        backend._insert = lambda v, first: events.append(('birth', float(v.T[0]))) or 2
        backend._window = lambda _: [1, 0]
        backend.map = lambda *args, **kw: events.append(('jointmap', float(view.T[0])))
        with tempfile.TemporaryDirectory() as directory:
            backend.output = Path(directory)
            with patch('torch.cuda.device', return_value=nullcontext()):
                result = backend.step(1, view, view.original_image, torch.ones(20, 20), torch.zeros(20, 20))
            row = json.loads((backend.output / 'mapping.jsonl').read_text())
        self.assertEqual(row['pruning_events'], [{'union_removed': {'static': 1, 'dynamic': 0}}])
        self.assertEqual(backend.gaussians.pruning_events, [])
        self.assertEqual(events[0], 'prebirth')
        self.assertEqual([row[0] for row in events[1:]], ['motion', 'birth', 'jointmap'])
        self.assertTrue(all(abs(row[1] - .01) < 1e-6 for row in events[1:]))
        self.assertEqual(result['prebirth_pose'], {'status': 'optimized'})

    def test_mapper_journal_separates_active_pose_without_mutating_source_camera(self):
        from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
        from src.flow_droid.observability.mapping import MappingObservationJournal
        mapper = Flow4DMapper.__new__(Flow4DMapper)
        mapper.device = torch.device('cpu')
        mapper.reader = SimpleNamespace()
        class Reader:
            fx = fy = 20.
            cx = cy = 10.
            fovx = fovy = 1.
            H_out = W_out = 20
            def __getitem__(self, frame):
                return frame, torch.full((1, 3, 20, 20), .5), torch.ones(20, 20), torch.eye(4)
        mapper.reader, mapper.projection = Reader(), torch.eye(4)
        active = camera()
        active.update_RT(torch.eye(3), torch.tensor([.012, 0., 0.]))
        mapper.backend = SimpleNamespace(options={}, viewpoints={1: active},
            step=lambda *args: {'prebirth_pose': {'status': 'optimized', 'updates': 15}})
        with tempfile.TemporaryDirectory() as directory:
            mapper.observation_journal = MappingObservationJournal(directory)
            compatible = mapper._map_node(1, torch.eye(4), torch.zeros(20, 20),
                                         SimpleNamespace(available_frame=3), kind='keyframe')
            mapper.observation_journal.close()
            rows = [json.loads(row) for row in Path(directory, 'observations.jsonl').read_text().splitlines()]
        torch.testing.assert_close(compatible.T, torch.zeros(3))
        self.assertEqual(rows[-1]['source_w2c'], torch.eye(4).tolist())
        self.assertAlmostEqual(rows[-1]['active_w2c'][0][3], .012, places=6)
        self.assertEqual(rows[-1]['prebirth_pose']['updates'], 15)

    def test_render_exception_restores_map_and_original_camera_parameter_flags(self):
        view, model = camera(), CpuMap()
        def renderer(_):
            self.assertFalse(model.xyz.requires_grad)
            raise RuntimeError('injected renderer failure')
        with self.assertRaisesRegex(RuntimeError, 'injected renderer'):
            self.refine(view, model, renderer)
        self.assertTrue(model.xyz.requires_grad)
        self.assertFalse(model.frozen.requires_grad)
        self.assertFalse(view.cam_trans_delta.requires_grad)
        torch.testing.assert_close(view.w2c, torch.eye(4))

    def test_existing_joint_camera_optimizer_keeps_live_parameter_references(self):
        view = camera()
        view.cam_rot_delta.requires_grad_(True)
        view.cam_trans_delta.requires_grad_(True)
        optimizer = torch.optim.SGD([view.cam_rot_delta, view.cam_trans_delta], lr=.001)
        self.refine(view=view)
        self.assertIs(optimizer.param_groups[0]['params'][0], view.cam_rot_delta)
        self.assertIs(optimizer.param_groups[0]['params'][1], view.cam_trans_delta)
        self.assertTrue(view.cam_rot_delta.requires_grad)
        self.assertTrue(view.cam_trans_delta.requires_grad)
        view.cam_trans_delta.sum().backward()
        optimizer.step()
        torch.testing.assert_close(view.cam_trans_delta, torch.full((3,), -.001))

    def test_iteration_validator_rejects_nonintegral_nonfinite_and_negative(self):
        from src.flow_droid.mapping.prebirth_pose import validate_prebirth_iterations
        for value in (True, -1, 1.5, float('nan'), float('inf'), None, '15'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_prebirth_iterations(value)
        self.assertEqual(validate_prebirth_iterations(0), 0)
        self.assertEqual(validate_prebirth_iterations(15), 15)


if __name__ == '__main__':
    unittest.main()
