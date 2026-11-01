"""CPU behavioral oracles for frozen-map geometric camera optimization."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class GeometryPoseWindowTests(unittest.TestCase):
    def api(self):
        target = Path(__file__).parents[1]/'src/flow_droid/mapping/geometric_pose_window.py'
        self.assertTrue(target.exists(), 'geometric pose-window implementation is missing')
        return importlib.import_module('src.flow_droid.mapping.geometric_pose_window')

    def scene(self):
        rng = np.random.default_rng(73)
        return torch.from_numpy(rng.uniform([-1., -.7, 2.], [1., .7, 4.], (192, 3)))

    def pose(self, tx=0., angle=0.):
        value = torch.eye(4, dtype=torch.float64)
        c, s = np.cos(angle), np.sin(angle)
        value[:3, :3] = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        value[0, 3] = tx
        return value

    def observation(self, uid, world, truth, initial):
        api = self.api()
        local = world@truth[:3, :3].T+truth[:3, 3]
        return api.GeometryObservation(uid, local, initial.clone(), initial.clone())

    def test_switch_validation_and_disabled_identity(self):
        api = self.api()
        self.assertEqual(api.validate_geometric_window(0), 0)
        self.assertEqual(api.validate_geometric_window(3), 3)
        for bad in (True, -1, 1, 2.5, float('nan')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                api.validate_geometric_window(bad)
        obs = self.observation(5, self.scene(), self.pose(), self.pose(.02))
        poses, report = api.optimize_geometric_window([obs], self.scene(), settings={'iterations': 0})
        self.assertEqual(report['status'], 'disabled')
        torch.testing.assert_close(poses[5], obs.active_w2c, atol=0, rtol=0)

    def test_w2c_translation_and_rotation_move_toward_geometric_truth(self):
        api = self.api(); world = self.scene()
        truth, initial = self.pose(.03, .012), self.pose(.05, .018)
        obs = self.observation(5, world, truth, initial)
        poses, report = api.optimize_geometric_window([obs], world, settings={'iterations': 60})
        self.assertEqual(report['status'], 'optimized')
        self.assertLess(float(torch.linalg.norm(poses[5]-truth)), .25*float(torch.linalg.norm(initial-truth)))
        self.assertLess(report['objective_final'], report['objective_initial'])
        self.assertGreater(report['max_translation_gradient'], 0)
        self.assertGreater(report['max_rotation_gradient'], 0)
        torch.testing.assert_close(obs.source_w2c, initial, atol=0, rtol=0)

    def test_multiview_geometry_converges_and_first_anchor_is_unchanged(self):
        api = self.api(); world = self.scene()
        truths = [self.pose(), self.pose(.08, .012), self.pose(.16, .023)]
        initial = [truths[0], self.pose(.096, .016), self.pose(.145, .018)]
        obs = [self.observation(i, world, truths[i], initial[i]) for i in range(3)]
        poses, report = api.optimize_geometric_window(obs, world, anchor_uid=0, settings={'iterations': 60})
        torch.testing.assert_close(poses[0], truths[0], atol=0, rtol=0)
        self.assertGreater(report['pair_correspondences'], 0)
        self.assertEqual(report['relative_edges'], 2)
        for i in (1, 2):
            self.assertLess(float(torch.linalg.norm(poses[i]-truths[i])), .35*float(torch.linalg.norm(initial[i]-truths[i])))

    def test_missing_support_and_nonfinite_map_never_change_camera(self):
        api = self.api(); initial = self.pose(.02)
        obs = self.observation(9, self.scene(), self.pose(), initial)
        for points in (torch.empty(0, 3), torch.full((60, 3), float('nan')), self.scene()+100):
            with self.subTest(shape=points.shape):
                poses, report = api.optimize_geometric_window([obs], points)
                self.assertEqual(report['status'], 'fallback')
                self.assertEqual(report['accepted_steps'], 0)
                torch.testing.assert_close(poses[9], initial, atol=0, rtol=0)

    def test_native_initial_flat_empty_gaussian_map_is_a_no_map_fallback(self):
        api = self.api()
        # GaussianModel.__init__ uses empty(0), before first-node insertion.
        model = SimpleNamespace(get_xyz=torch.empty(0), dygs=torch.empty(0,dtype=torch.bool))
        points = api.static_map_points(model)
        self.assertEqual(tuple(points.shape), (0, 3))
        initial = self.pose()
        obs = self.observation(0, self.scene(), initial, initial)
        poses, report = api.optimize_geometric_window([obs], points, anchor_uid=0)
        self.assertEqual(report['fallback'], 'no_static_map')
        self.assertEqual(report['accepted_steps'], 0)
        torch.testing.assert_close(poses[0], initial, atol=0, rtol=0)

    def test_map_offsets_gmm_gradients_adam_and_rng_are_unchanged(self):
        api = self.api(); world = self.scene()
        model = SimpleNamespace(get_xyz=torch.nn.Parameter(world.clone()),
            dygs=torch.zeros(len(world), dtype=torch.bool),
            offset=torch.nn.Parameter(torch.tensor([.2], dtype=torch.float64)),
            gmm=torch.nn.Parameter(torch.tensor([.4], dtype=torch.float64)))
        model.optimizer = torch.optim.Adam([model.get_xyz, model.offset, model.gmm], lr=.01)
        (model.get_xyz.square().sum()+model.offset.square().sum()+model.gmm.square().sum()).backward()
        model.optimizer.step()
        parameters = [p for group in model.optimizer.param_groups for p in group['params']]
        values = [p.detach().clone() for p in parameters]
        gradients = [p.grad.clone() for p in parameters]
        moments = copy.deepcopy(model.optimizer.state_dict()); rng = torch.get_rng_state().clone()
        points = api.static_map_points(model)
        obs = self.observation(7, points, self.pose(), self.pose(.02))
        api.optimize_geometric_window([obs], points)
        for p, value, grad in zip(parameters, values, gradients):
            torch.testing.assert_close(p, value, atol=0, rtol=0)
            torch.testing.assert_close(p.grad, grad, atol=0, rtol=0)
        for key, state in moments['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(value, model.optimizer.state_dict()['state'][key][name], atol=0, rtol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_measured_depth_sampling_excludes_dynamic_unknown_and_holes(self):
        api = self.api(); depth = np.ones((20, 24), dtype=np.float32)
        depth[0] = 0; depth[1] = np.nan
        mask = torch.ones(20, 24, dtype=torch.bool); mask[:, :6] = False
        camera = SimpleNamespace(uid=4, depth=depth, motion_mask=mask, fx=30., fy=30.,
            cx=12., cy=10., source_w2c=self.pose(), w2c=self.pose())
        obs = api.observation_from_camera(camera, max_points=1000)
        self.assertEqual(len(obs.points_camera), 18*18)
        self.assertTrue(bool(torch.isfinite(obs.points_camera).all()))
        self.assertTrue(bool((obs.uv[:, 0] >= 6).all()))
        self.assertTrue(bool((obs.uv[:, 1] >= 2).all()))

    def test_fixed_reference_and_source_relative_total_bounds(self):
        api = self.api(); world = self.scene()
        obs = [self.observation(0, world, self.pose(), self.pose()),
               self.observation(1, world, self.pose(.04), self.pose())]
        poses, report = api.optimize_geometric_window(obs, world, fixed_uids=[0],
            settings={'iterations': 30, 'max_translation_total_m': .006})
        torch.testing.assert_close(poses[0], self.pose(), atol=0, rtol=0)
        self.assertLessEqual(float(torch.linalg.norm(torch.linalg.inv(poses[1])[:3, 3])), .006+1e-10)
        self.assertTrue(bool(torch.isfinite(poses[1]).all()))

    def test_geometric_camera_jacobian_matches_finite_difference(self):
        api = self.api(); points = self.scene()[:9].numpy(); pose = self.pose(.02, .017).numpy()
        actual = api._world_jacobian(points, pose)
        numerical = np.empty_like(actual)
        for k in range(6):
            step = np.zeros(6); step[k] = 1e-6
            numerical[:, :, k] = (api._world(points, api._increment(pose, step))
                                  - api._world(points, api._increment(pose, -step)))/(2e-6)
        np.testing.assert_allclose(actual, numerical, atol=1e-8, rtol=1e-6)

    def test_occluded_map_and_invalid_pose_are_finite_fallbacks(self):
        api = self.api(); depth = np.ones((20,24), dtype=np.float64)*2
        view = SimpleNamespace(uid=4, depth=depth, motion_mask=torch.ones(20,24,dtype=torch.bool),
            fx=30., fy=30., cx=12., cy=10., source_w2c=self.pose(), w2c=self.pose())
        obs = api.observation_from_camera(view)
        world = obs.points_camera.clone(); world[:, 2] += .25
        _, report = api.optimize_geometric_window([obs], world, settings={'max_map_distance_m': .4})
        self.assertEqual(report['status'], 'fallback')
        self.assertEqual(report['map_correspondences'], 0)
        obs.active_w2c[0,0] = float('nan')
        _, report = api.optimize_geometric_window([obs], world)
        self.assertEqual(report['fallback'], 'nonfinite_input_pose')
        json.dumps(report, allow_nan=False)

    def test_real_backend_hook_updates_camera_only_and_journals_anchor(self):
        self.api()
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend, FlowCamera
        yy, xx = np.mgrid[:32,:40]
        depth = 2+.1*np.sin(xx/7)+.1*np.cos(yy/6)
        def camera(uid, tx):
            view = FlowCamera(uid=uid, backend=SimpleNamespace(device=torch.device('cpu')),
                fx=60., fy=60., cx=20., cy=16., depth=depth,
                motion_mask=torch.ones(32,40,dtype=torch.bool),
                projection_matrix=torch.eye(4,dtype=torch.float64), source_w2c=self.pose(tx))
            view.update_RT(self.pose(tx)[:3,:3],self.pose(tx)[:3,3])
            return view
        anchor, incoming = camera(0,0), camera(4,.01)
        world = self.api().observation_from_camera(anchor).points_camera
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.gaussians = SimpleNamespace(get_xyz=torch.nn.Parameter(world.clone()),
                                             dygs=torch.zeros(len(world),dtype=torch.bool))
        backend.viewpoints={0:anchor};backend.geometric_pose_window=3
        backend.revise_pose=lambda *args: self.fail('geometry fit must not rebase the frozen map')
        before = backend.gaussians.get_xyz.detach().clone()
        with tempfile.TemporaryDirectory() as folder:
            backend.output=Path(folder)
            report=backend._geometric_pose_window(incoming,False)
            saved=json.loads((backend.output/'geometric_pose_window.jsonl').read_text())
        self.assertEqual(report['status'],'optimized')
        self.assertEqual(saved['window_frame_ids'],[0,4])
        self.assertEqual(saved['anchor_uid'],0)
        self.assertLess(abs(float(incoming.w2c[0,3])),.003)
        torch.testing.assert_close(incoming.source_w2c,self.pose(.01),atol=0,rtol=0)
        torch.testing.assert_close(anchor.w2c,self.pose(),atol=0,rtol=0)
        torch.testing.assert_close(backend.gaussians.get_xyz,before,atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
