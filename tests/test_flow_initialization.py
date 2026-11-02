"""CPU metric geometry and real tracker/filler wiring; native BA is substituted."""
import importlib.util
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from src.flow_droid.tracking.geometric_frontend import GeometryFrontend
from src.flow_droid.tracking.localization_runtime import store_sensor_depth


class PixelFlow:
    """Known source-to-target metric planar motion, with optional dynamic pixels."""
    def __init__(self, translation=.1, angle=0., dynamic=False):
        y, x = np.mgrid[:80, :80].astype(np.float32)
        c, s = np.cos(angle), np.sin(angle)
        self.forward = torch.from_numpy(np.stack((
            c*(x-40)-s*(y-40)+40+40*translation-x,
            s*(x-40)+c*(y-40)+40-y)))
        self.backward = torch.from_numpy(np.stack((
            c*(x-40-40*translation)+s*(y-40)+40-x,
            -s*(x-40-40*translation)+c*(y-40)+40-y)))
        if dynamic:
            self.forward[:, 25:45, 25:45] = 0
            self.backward[:, 25:45, 25:45] = 0
        self.calls = 0

    def __call__(self, first, second):
        self.calls += 1
        return self.forward if self.calls % 2 else self.backward


def initializer_class(test):
    name = 'src.flow_droid.tracking.flow_initialization'
    test.assertIsNotNone(importlib.util.find_spec(name),
                         'per-input flow initialization is not implemented')
    from src.flow_droid.tracking.flow_initialization import FlowInitializer
    return FlowInitializer


class FlowInitializationTests(unittest.TestCase):
    def setUp(self):
        self.cls = initializer_class(self)
        self.image = torch.zeros(3, 80, 80)
        self.depth = torch.full((80, 80), 2.)
        self.k = torch.tensor([80., 80., 40., 40.])

    def make(self, flow=None):
        helper = GeometryFrontend(SimpleNamespace(), {'flow_init': True},
                                  estimator=flow or PixelFlow())
        return self.cls(helper), helper

    def anchor(self, initializer, w2c=None, frame=0):
        pose, report = initializer.propose(frame, self.image, self.depth, self.k)
        self.assertIsNone(pose)
        self.assertEqual(report['reason'], 'no_previous_input')
        initializer.observe(frame, np.eye(4) if w2c is None else w2c,
                            'tracked_keyframe')

    def test_metric_fit_left_composes_bounded_motion_with_final_rotated_w2c(self):
        initializer, helper = self.make(PixelFlow(angle=np.pi/2, dynamic=True))
        previous = np.eye(4)
        previous[:3, :3] = Rotation.from_euler('x', .4).as_matrix()
        previous[:3, 3] = [1., 2., 3.]
        self.anchor(initializer, previous)
        proposal, report = initializer.propose(1, self.image, self.depth, self.k)
        self.assertEqual(report['status'], 'accepted')
        self.assertGreater(report['fit']['inliers'], 30)
        self.assertGreaterEqual(report['fit']['occupied_cells'], 6)
        coverage = report['static_coverage']
        self.assertGreater(coverage, .4)
        self.assertLess(coverage, .95)  # Unsupported/dynamic pixels are excluded.
        relative = np.eye(4)
        relative[:3, :3] = Rotation.from_euler('z', .1*coverage, degrees=True).as_matrix()
        relative[0, 3] = .01*coverage
        np.testing.assert_allclose(proposal, relative @ previous, atol=2e-6)
        np.testing.assert_allclose(np.linalg.inv(proposal),
                                   np.linalg.inv(relative @ previous), atol=2e-6)
        self.assertAlmostEqual(report['raw_translation_m'], .1, places=5)
        self.assertAlmostEqual(report['raw_rotation_deg'], 90., places=4)
        self.assertLessEqual(report['applied_translation_m'], .01)
        self.assertLessEqual(report['applied_rotation_deg'], .1)
        self.assertEqual((helper.cache_misses, helper.raft_forward_count), (1, 2))
        self.assertEqual(report['raft_forward_delta'], 2)
        json.dumps(report, allow_nan=False)

    def test_tiny_and_zero_metric_motion_are_never_amplified(self):
        for translation, angle in ((1e-4, 1e-5), (0., 0.)):
            with self.subTest(translation=translation, angle=angle):
                initializer, _ = self.make(PixelFlow(translation, angle))
                self.anchor(initializer)
                proposal, report = initializer.propose(1, self.image, self.depth, self.k)
                self.assertEqual(report['status'], 'accepted')
                self.assertLessEqual(report['applied_translation_m'], report['raw_translation_m'])
                self.assertLessEqual(report['applied_rotation_deg'], report['raw_rotation_deg'])
                self.assertAlmostEqual(proposal[0, 3], translation, delta=3e-7)
                np.testing.assert_allclose(proposal[:3, :3],
                    Rotation.from_euler('z', angle).as_matrix(), atol=3e-7)

    def test_missing_and_degenerate_depth_fall_back_then_recover(self):
        initializer, helper = self.make()
        self.anchor(initializer)
        for frame, depth in ((1, None), (2, self.depth), (3, torch.zeros_like(self.depth)),
                             (4, self.depth), (5, self.depth)):
            pose, report = initializer.propose(frame, self.image, depth, self.k)
            if frame < 5:
                self.assertIsNone(pose)
                self.assertEqual(report['status'], 'fallback')
            else:
                self.assertIsNotNone(pose)
            initializer.observe(frame, np.eye(4), 'tracked_local')
            json.dumps(report, allow_nan=False)
        self.assertNotIn((0, 1), helper.cache)
        self.assertNotIn((1, 2), helper.cache)
        self.assertEqual(helper.raft_forward_count, 2)

    def test_spatially_concentrated_and_inconsistent_flow_preserve_support_gates(self):
        for concentrated in (False, True):
            flow = PixelFlow()
            if concentrated:
                flow.forward[:, 24:] = float('nan')
                flow.backward[:, 24:] = float('nan')
                flow.forward[:, :, 24:] = float('nan')
                flow.backward[:, :, 24:] = float('nan')
            else:
                flow.backward.zero_()
            initializer, _ = self.make(flow)
            self.anchor(initializer)
            proposal, report = initializer.propose(1, self.image, self.depth, self.k)
            self.assertIsNone(proposal)
            self.assertEqual(report['reason'], 'insufficient_support')

    def test_previous_input_owns_tensors_and_uses_final_pose_after_nonkeyframe(self):
        initializer, helper = self.make(PixelFlow(1e-4))
        self.anchor(initializer)
        proposal, _ = initializer.propose(3, self.image, self.depth, self.k)
        final = np.eye(4)
        final[1, 3] = .2  # Local BA output deliberately differs from its seed.
        initializer.observe(3, final, 'tracked_local')
        self.image.fill_(1.)
        self.depth.zero_()
        final[1, 3] = 100.
        proposal, report = initializer.propose(4, torch.zeros_like(self.image),
                                              torch.full_like(self.depth, 2.), self.k)
        self.assertIsNotNone(proposal)
        self.assertAlmostEqual(proposal[1, 3], .2, places=6)
        self.assertEqual(report['reference_frame_id'], 3)
        self.assertEqual(report['source_pose_provenance'], 'tracked_local')
        self.assertIn((3, 4), helper.cache)
        initializer.observe(4, None, 'warmup')
        proposal, report = initializer.propose(5, self.image, self.depth, self.k)
        self.assertIsNone(proposal)
        self.assertEqual(report['reference_frame_id'], 4)
        self.assertEqual(report['reason'], 'previous_input_untracked')

    def test_cached_image_evidence_is_recomposed_with_the_observed_pose(self):
        first, helper = self.make(PixelFlow(1e-4))
        self.anchor(first)
        first.propose(1, self.image, self.depth, self.k)
        second = self.cls(helper)
        final = np.eye(4)
        final[2, 3] = 7.
        self.anchor(second, final)
        proposal, report = second.propose(1, self.image, self.depth, self.k)
        self.assertAlmostEqual(proposal[2, 3], 7., places=6)
        self.assertEqual(report['cache_hit_delta'], 1)
        self.assertEqual(report['raft_forward_delta'], 0)

    def test_invalid_se3_and_nonfinite_coverage_are_json_safe_fallbacks(self):
        for invalid in ('nan', 'reflection', 'scale', 'coverage', 'overflow'):
            with self.subTest(invalid=invalid):
                initializer, helper = self.make()
                self.anchor(initializer)
                transform = np.eye(4)
                if invalid == 'nan': transform[0, 3] = np.nan
                if invalid == 'reflection': transform[0, 0] = -1
                if invalid == 'scale': transform[0, 0] = 2
                if invalid == 'overflow': transform[:3, 3] = 1e308
                mask = torch.ones(80, 80)
                if invalid == 'coverage': mask.fill_(float('nan'))
                helper.pair_evidence = lambda *args, **kwargs: {
                    'transform': transform, 'static_reliability': mask,
                    'support': torch.ones_like(mask, dtype=torch.bool),
                    'conflict': torch.zeros_like(mask, dtype=torch.bool),
                    'summary': {'status': 'accepted'}}
                proposal, report = initializer.propose(1, self.image, self.depth, self.k)
                self.assertIsNone(proposal)
                self.assertEqual(report['status'], 'fallback')
                json.dumps(report, allow_nan=False)

    def test_estimator_exception_retains_current_attempt_and_propagates(self):
        initializer, helper = self.make()
        self.anchor(initializer)
        def fail(*args):
            raise RuntimeError('injected RAFT failure')
        helper.estimator = fail
        with self.assertRaisesRegex(RuntimeError, 'injected RAFT failure'):
            initializer.propose(1, self.image, self.depth, self.k)
        report = helper.events[-1]
        self.assertEqual(report['frame_id'], 1)
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['raft_forward_delta'], 1)
        self.assertGreaterEqual(report['seconds'], 0.)
        self.assertNotIn((0, 1), helper.cache)
        json.dumps(report, allow_nan=False)

    def test_flow_only_option_stores_measured_depth_and_enables_geometry(self):
        video = SimpleNamespace(cfg={'tracking': {'localization_experiments': {'flow_init': True}}})
        store_sensor_depth(video, 1, self.depth, (80, 80))
        self.assertTrue(hasattr(video, 'localization_sensor_depths'))
        initializer, helper = self.make()
        self.anchor(initializer)
        proposal, _ = initializer.propose(1, self.image, video.localization_sensor_depths[1], self.k)
        self.assertIsNotNone(proposal)
        self.assertEqual(helper.raft_forward_count, 2)


class CpuVideo:
    """CPU storage with DepthVideo's append/scratch mutation contracts."""
    def __init__(self, cfg, output):
        self.cfg, self.output, self.device = cfg, output, 'cpu'
        self.counter = SimpleNamespace(value=0)
        self.down_scale = 8
        self.enable_affine_transform = False
        self.timestamp = torch.zeros(10)
        self.images = torch.zeros(10, 3, 80, 80)
        self.poses = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]*10)
        self.disps = torch.ones(10, 10, 10)
        self.mono_disps = torch.full_like(self.disps, .5)
        self.intrinsics = torch.zeros(10, 4)
        self.fmaps = torch.zeros(10, 1, 128, 10, 10)
        self.nets = torch.zeros(10, 128, 10, 10)
        self.inps = torch.zeros_like(self.nets)
        self.append_seeds = {}

    def get_lock(self):
        return nullcontext()

    def __setitem__(self, index, item):
        names = ('timestamp', 'images', 'poses', 'disps', None,
                 'intrinsics', 'fmaps', 'nets', 'inps')
        for name, value in zip(names, item):
            if name is not None and value is not None:
                getattr(self, name)[index] = value

    def append(self, *item):
        index = self.counter.value
        self[index] = item
        self.append_seeds[int(item[0])] = self.poses[index].clone()
        self.counter.value += 1

    def get_pose(self, index, device):
        from lietorch import SE3
        return SE3(self.poses[index].clone()).inv().matrix()


class CpuStream:
    def __init__(self, frames=7):
        self.current_frame = None
        self.frames = frames

    def __len__(self):
        return self.frames

    def __getitem__(self, frame):
        self.current_frame = frame
        return frame, torch.zeros(1, 3, 80, 80), (
            torch.zeros(80, 80) if frame == 6 else torch.full((80, 80), 2.)), None

    def get_intrinsic(self):
        return torch.tensor([80., 80., 40., 40.])


class FlowInitializationWiringTests(unittest.TestCase):
    def run_tracker(self, output, flag=True, *, failing_frame=None, flow_failing_frame=None,
                    unknown_frames=(), frames=7):
        from src.tracker import Tracker
        from src.trajectory_filler import PoseTrajectoryFiller
        stream = CpuStream(frames)
        original_getitem = stream.__class__.__getitem__
        if unknown_frames:
            class UnknownDepthStream(CpuStream):
                def __getitem__(self, frame):
                    timestamp, image, depth, pose = original_getitem(self, frame)
                    return timestamp, image, torch.zeros(80, 80) if frame in unknown_frames else depth, pose
            stream = UnknownDepthStream(frames)
        options = {} if flag is None else {'flow_init': flag}
        cfg = {'device': 'cpu', 'scene': 'test', 'debug': False,
               'data': {'output': output},
               'mapping': {'enable': False, 'full_resolution': False,
                           'uncertainty_params': {'activate': False}},
               'tracking': {'causal_tracking': True, 'depth_prior': 'sensor',
                            'localization_experiments': options,
                            'force_keyframe_every_n_frames': 0,
                            'uncertainty_params': {'activate': False, 'visualize': False},
                            'motion_filter': {'thresh': 2.5},
                            'frontend': {'window': 5, 'enable_online_ba': False},
                            'backend': {'ba_freq': 20}}}
        video = CpuVideo(cfg, output)
        def features(images):
            return torch.zeros(1, 1, 128, 10, 10)
        def context(images):
            return torch.zeros(1, 1, 256, 10, 10)
        def update(*args):
            motion = 0. if stream.current_frame == 3 else 10.
            return None, torch.full((1, 1, 10, 10, 2), motion), None
        net = SimpleNamespace(fnet=features, cnet=context, update=update)
        graph_seeds, graph_updates, scratch_before = {}, {}, {}
        class CpuFrontend:
            warmup = 3
            is_initialized = False
            def __call__(self, force, writer):
                frame = stream.current_frame
                if frame == 4:  # Candidate admitted, then deleted by frontend.
                    video.counter.value -= 1
                self.is_initialized = frame >= 2
                last = video.counter.value-1
                if self.is_initialized and int(video.timestamp[last]) == frame:
                    video.poses[last] = torch.tensor([0., .02*frame, 0., 0., 0., 0., 1.])
                video.poses[video.counter.value] = torch.tensor([-.3, .4, .5, 0., 0., 0., 1.])
                if frame in (3, 4):
                    scratch_before[frame] = {
                        name: value.clone() for name, value in vars(video).items()
                        if torch.is_tensor(value)}
            def initialize_second_stage(self, writer):
                pass
        class CpuGraph:
            def __init__(self, target, update_op, device):
                self.video = target
                self.frame = stream.current_frame
                self.index = target.counter.value-1
                graph_seeds[self.frame] = target.poses[self.index].clone()
                graph_updates[self.frame] = 0
            def add_factors(self, ii, jj):
                if any(int(video.timestamp[i]) >= self.frame for i in ii):
                    raise AssertionError('future factor in causal scratch solve')
            def update(self, first, end, **kwargs):
                graph_updates[self.frame] += 1
                self.video.poses[first] = torch.tensor([0., .02*self.frame, 0., 0., 0., 0., 1.])
                self.video.disps[first-1] = -7.  # Must be rolled back on success/failure.
                if self.frame == failing_frame:
                    raise RuntimeError('injected scratch BA failure')
        flow = PixelFlow(1e-4)
        def estimate_flow(first, second):
            if stream.current_frame == flow_failing_frame:
                raise RuntimeError('injected RAFT failure')
            return flow(first, second)
        helper = GeometryFrontend(video, options, estimator=estimate_flow)
        if flag:
            video._localization_geometry_frontend = helper
        filler = PoseTrajectoryFiller(cfg, net, video, SimpleNamespace(), device='cpu')
        slam = SimpleNamespace(cfg=cfg, droid_net=net, video=video, verbose=False,
            save_dir=output, traj_filler=filler, printer=SimpleNamespace(update_pbar=lambda: None))
        writer = SimpleNamespace(add_text=lambda *args: None)
        pipe = SimpleNamespace(send=lambda message: None)
        with patch('src.tracker.Frontend', return_value=CpuFrontend()), \
             patch('src.tracker.Backend', return_value=SimpleNamespace()), \
             patch('src.motion_filter.CorrBlock', return_value=lambda coords: None), \
             patch('src.trajectory_filler.FactorGraph', CpuGraph), \
             patch.object(torch.Tensor, 'cuda', lambda tensor, *args, **kwargs: tensor):
            tracker = Tracker(slam, pipe, writer)
            if failing_frame is not None or flow_failing_frame is not None:
                message = 'injected scratch BA failure' if failing_frame is not None else 'injected RAFT failure'
                with self.assertRaisesRegex(RuntimeError, message):
                    tracker.run(stream)
            else:
                tracker.run(stream)
        rows = [json.loads(line) for line in (Path(output)/'causal_trajectory.jsonl').read_text().splitlines()]
        return SimpleNamespace(video=video, tracker=tracker, helper=helper, flow=flow, rows=rows,
            seeds=graph_seeds, updates=graph_updates, before=scratch_before)

    def test_every_input_candidate_and_reused_scratch_slot_receive_one_flow_seed(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output)
            event_path = Path(output)/'localization_events.jsonl'
            self.assertTrue(event_path.is_file(), 'enabled flow initialization emitted no attempts')
            events = [json.loads(line) for line in event_path.read_text().splitlines()]
            metadata = json.loads((Path(output)/'causal_metadata.json').read_text())
        self.assertEqual([event['frame_id'] for event in events], list(range(7)))
        self.assertEqual([event['reference_frame_id'] for event in events], [None, 0, 1, 2, 3, 4, 5])
        self.assertEqual([row['status'] for row in result.rows],
            ['warmup', 'warmup', 'tracked_keyframe', 'tracked_local', 'tracked_local',
             'tracked_keyframe', 'tracked_keyframe'])
        for frame, source_y in ((3, .04), (4, .06)):
            np.testing.assert_allclose(result.seeds[frame][:3], [1e-4, source_y, 0.], atol=4e-7)
            self.assertEqual(result.updates[frame], 12)
            self.assertEqual(events[frame]['scratch_seed'], 'flow_init')
        np.testing.assert_allclose(result.video.append_seeds[4][:3], [1e-4, .06, 0.], atol=4e-7)
        np.testing.assert_allclose(result.video.append_seeds[5][:3], [1e-4, .08, 0.], atol=4e-7)
        self.assertEqual(events[5]['source_pose_provenance'], 'tracked_local')
        self.assertEqual(events[6]['candidate_seed'], 'legacy')
        np.testing.assert_allclose(result.video.append_seeds[6][:3], [-.3, .4, .5], atol=1e-7)
        for frame in range(7):
            self.assertEqual(result.rows[frame]['flow_initialization'], events[frame])
        self.assertIn((2, 3), result.helper.cache)
        self.assertIn((3, 4), result.helper.cache)
        self.assertEqual(result.flow.calls, 6)  # Three supported pairs, two RAFT directions.
        self.assertFalse(hasattr(result.video, 'flow_initializer'))
        for name in ('src/flow_droid/tracking/flow_initialization.py',
                     'src/flow_droid/tracking/geometric_frontend.py',
                     'src/flow_droid/tracking/rigid_geometry.py',
                     'src/flow_droid/mapping/u2d_flow.py'):
            self.assertIn(name, metadata['source_hashes'])

    def test_disabled_and_absent_flag_have_identical_poses_and_no_raft_or_sensor_state(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            disabled = self.run_tracker(first, False)
            absent = self.run_tracker(second, None)
            for result, output in ((disabled, first), (absent, second)):
                self.assertEqual(result.flow.calls, 0)
                self.assertFalse(hasattr(result.video, 'localization_sensor_depths'))
                self.assertFalse((Path(output)/'localization_events.jsonl').exists())
                self.assertTrue(all('flow_initialization' not in row for row in result.rows))
                np.testing.assert_allclose(result.seeds[3][:3],
                    [.2994006, -.3192807, -.499001], atol=4e-7)
                np.testing.assert_allclose(result.video.append_seeds[5][:3], [-.3, .4, .5], atol=1e-7)
            torch.testing.assert_close(disabled.video.poses, absent.video.poses, atol=0, rtol=0)
            np.testing.assert_array_equal(disabled.rows[3]['c2w'], absent.rows[3]['c2w'])

    def test_seeded_scratch_ba_failure_restores_all_slot_and_source_tensors(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output, failing_frame=3)
            events = [json.loads(line) for line in (Path(output)/'localization_events.jsonl').read_text().splitlines()]
        for name, value in result.before[3].items():
            torch.testing.assert_close(getattr(result.video, name), value, atol=0, rtol=0, msg=name)
        self.assertEqual(result.video.counter.value, 3)
        self.assertEqual(result.rows[-1]['status'], 'failed')
        self.assertIsNone(result.rows[-1]['c2w'])
        self.assertEqual(result.rows[2]['status'], 'tracked_keyframe')
        np.testing.assert_allclose(result.seeds[3][:3], [1e-4, .04, 0.], atol=4e-7)
        self.assertEqual([event['frame_id'] for event in events], [0, 1, 2, 3])
        self.assertEqual(result.rows[-1]['flow_initialization'], events[-1])

    def test_unsupported_ordinary_frame_retains_legacy_scratch_seed(self):
        with tempfile.TemporaryDirectory() as enabled_output, tempfile.TemporaryDirectory() as legacy_output:
            enabled = self.run_tracker(enabled_output, unknown_frames=(3,))
            legacy = self.run_tracker(legacy_output, False, unknown_frames=(3,))
        torch.testing.assert_close(enabled.seeds[3], legacy.seeds[3], atol=0, rtol=0)
        self.assertEqual(enabled.rows[3]['flow_initialization']['scratch_seed'], 'legacy')
        self.assertEqual(enabled.rows[3]['flow_initialization']['status'], 'fallback')
        self.assertEqual(enabled.rows[5]['flow_initialization']['reference_frame_id'], 4)
        self.assertEqual(enabled.rows[5]['flow_initialization']['status'], 'accepted')

    def test_successful_seeded_scratch_restores_all_video_tensors(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output, frames=4)
        for name, value in result.before[3].items():
            torch.testing.assert_close(getattr(result.video, name), value, atol=0, rtol=0, msg=name)
        self.assertEqual(result.video.counter.value, 3)
        self.assertEqual(result.rows[3]['status'], 'tracked_local')

    def test_raft_failure_clears_previous_proposal_and_journals_current_attempt(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output, flow_failing_frame=4)
            events = [json.loads(line) for line in (Path(output)/'localization_events.jsonl').read_text().splitlines()]
        self.assertIsNone(result.tracker.motion_filter.flow_initial_w2c)
        self.assertEqual(result.rows[-1]['status'], 'failed')
        self.assertEqual(result.rows[-1]['frame_id'], 4)
        self.assertEqual(result.rows[-1]['flow_initialization'], events[-1])
        self.assertEqual(events[-1]['status'], 'failed')
        self.assertEqual(events[-1]['reference_frame_id'], 3)
        self.assertEqual(events[-1]['raft_forward_delta'], 1)

    def test_flow_initialization_requires_causal_tracking_before_native_construction(self):
        from src.tracker import Tracker
        slam = SimpleNamespace(cfg={'tracking': {'causal_tracking': False,
            'localization_experiments': {'flow_init': True}}})
        with self.assertRaisesRegex(ValueError, 'requires causal tracking'):
            Tracker(slam, None, None)


if __name__ == '__main__':
    unittest.main()
