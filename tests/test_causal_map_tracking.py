"""CPU causal protocol and frozen-map regressions; native gradients need a GPU gate."""
import copy
import importlib
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_prebirth_pose import CpuMap, camera, translated_render


class CausalMapTrackingTests(unittest.TestCase):
    def tracking_module(self):
        name = 'src.flow_droid.mapping.causal_tracking'
        self.assertIsNotNone(importlib.util.find_spec(name), 'causal per-input tracking is missing')
        return importlib.import_module(name)

    def make_request(self, frame=8, status='tracked_local', uncertainty=True):
        module = self.tracking_module()
        return module.refinement_request(frame, status,
            torch.eye(4) if status.startswith('tracked_') else None,
            [1, 2] if status == 'tracked_local' else [],
            torch.zeros(20, 20) if uncertainty else None)

    def test_cpu_payload_owns_pose_and_mask_and_ack_rejects_wrong_type_frame_or_feedback(self):
        module = self.tracking_module()
        pose, mask = torch.eye(4), torch.zeros(20, 20)
        request = module.refinement_request(8, 'tracked_local', pose, [1, 2], mask)
        pose[0, 3], mask[0, 0] = 9., 9.
        self.assertEqual(float(request['source_c2w'][0, 3]), 0.)
        self.assertEqual(float(request['uncertainty'][0, 0]), 0.)
        self.assertEqual(request['source_c2w'].device.type, 'cpu')
        self.assertEqual(request['type'], 'refine_frame')
        module.validate_refinement_reply({'type': 'refine_frame_done', 'frame_id': 8}, 8)
        for reply in ('continue', {'type': 'continue', 'frame_id': 8},
                      {'type': 'refine_frame_done', 'frame_id': 9},
                      {'type': 'refine_frame_done', 'frame_id': 8, 'pose_feedback': []}):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                module.validate_refinement_reply(reply, 8)

    def test_horizon_includes_revision_availability_and_refuses_same_or_future_map(self):
        module = self.tracking_module()
        with tempfile.TemporaryDirectory() as output:
            tracking = module.CausalMapTracking(output, {'device': 'cpu'})
            tracking.observe_mapping([1, 2], 8, static_gaussians=2, dynamic_gaussians=1)
            for frame, expected in ((7, 'map_not_past'), (8, 'map_not_past')):
                reply = tracking.refine(self.make_request(frame), lambda _: self.fail('unsafe render'))
                self.assertEqual(reply['refinement']['fallback'], expected)
                self.assertEqual(reply['map_information_horizon'], 8)
                self.assertEqual(reply['map_version'], 1)
            tracking.observe_mapping([1, 2, 3], 9, static_gaussians=2, dynamic_gaussians=1)
            result = tracking.refine(self.make_request(10),
                lambda _: (torch.eye(4), {'status': 'unchanged', 'fallback': None, 'updates': 15}))
            self.assertEqual(result['status'], 'refined')
            self.assertEqual(result['map_information_horizon'], 9)
            self.assertEqual(result['map_version'], 2)
            tracking.close()

    def test_one_record_per_input_null_warmup_missing_map_mask_and_complete_online_metadata(self):
        module = self.tracking_module()
        with tempfile.TemporaryDirectory() as output:
            tracking = module.CausalMapTracking(output, {'device': 'cpu'})
            cases = [(0, 'warmup', None), (1, 'failed', None), (2, 'tracked_keyframe', 'no_map')]
            for frame, status, reason in cases:
                reply = tracking.refine(self.make_request(frame, status), lambda _: self.fail('no map render'))
                self.assertEqual(reply['refinement']['fallback'], reason)
            tracking.observe_mapping([0], 2, static_gaussians=1, dynamic_gaussians=0)
            tracking.refine(self.make_request(3, uncertainty=False), lambda _: self.fail('missing mask render'))
            request = self.make_request(4)
            request['uncertainty'].fill_(float('nan'))
            reply = tracking.refine(request, lambda _: self.fail('unknown mask render'))
            self.assertEqual(reply['refinement']['fallback'], 'unknown_support')
            with self.assertRaises(ValueError): tracking.refine(request, lambda _: None)
            tracking.finish(5)
            tracking.close()
            rows = [json.loads(row) for row in Path(output, 'refined_trajectory.jsonl').read_text().splitlines()]
            metadata = json.loads(Path(output, 'refined_metadata.json').read_text())
            self.assertEqual([row['frame_id'] for row in rows], list(range(5)))
            self.assertEqual([row['status'] for row in rows], ['warmup', 'failed', 'fallback', 'fallback', 'fallback'])
            self.assertIsNone(rows[0]['source_c2w'])
            self.assertIsNone(rows[1]['c2w'])
            self.assertEqual(rows[3]['refinement']['fallback'], 'missing_mask')
            self.assertEqual(metadata['status'], 'complete')
            self.assertEqual(metadata['completion_scope'], 'online_per_input_journal_only')
            self.assertFalse(Path(output, 'flow4d', 'final_refine_manifest.json').exists())
            required = {'frame_id', 'source_status', 'status', 'source_c2w', 'c2w',
                        'map_information_horizon', 'map_version', 'available_frame_id', 'refinement'}
            self.assertTrue(all(required <= row.keys() for row in rows))
            for row in rows[2:]: self.assertEqual(row['c2w'], row['source_c2w'])
            for name in ('src/flow_droid/mapping/causal_tracking.py',
                         'src/flow_droid/mapping/flow4d_backend.py',
                         'src/flow_droid/mapping/flow4d_mapper.py', 'src/tracker.py',
                         'src/trajectory_filler.py', 'src/flow_droid/observability/refined.py'):
                self.assertIn(name, metadata['source_hashes'])

    def test_any_solver_fallback_selects_source_even_after_real_accepted_updates(self):
        module = self.tracking_module()
        with tempfile.TemporaryDirectory() as output:
            tracking = module.CausalMapTracking(output, {'device': 'cpu'})
            tracking.observe_mapping([1], 3, static_gaussians=1, dynamic_gaussians=0)
            active = torch.eye(4); active[0, 3] = .01
            reply = tracking.refine(self.make_request(4), lambda _: (active,
                {'status': 'fallback', 'fallback': 'lost_static_support', 'updates': 5, 'support_pixels': 400}))
            self.assertEqual(reply['c2w'], torch.eye(4).tolist())
            self.assertEqual(reply['refinement']['updates'], 5)
            self.assertEqual(reply['refinement']['support_pixels'], 400)
            tracking.close()

    def test_delayed_insertion_transports_noncommuting_left_correction_without_rewriting_online(self):
        module = self.tracking_module()
        with tempfile.TemporaryDirectory() as output:
            tracking = module.CausalMapTracking(output, {'device': 'cpu'})
            tracking.observe_mapping([1], 3, static_gaussians=1, dynamic_gaussians=0)
            active = torch.tensor([[0., -1., 0., .01], [1., 0., 0., 0.],
                                   [0., 0., 1., 0.], [0., 0., 0., 1.]])
            reply = tracking.refine(self.make_request(4), lambda _: (active,
                {'status': 'optimized', 'fallback': None, 'updates': 15}))
            before = Path(output, 'refined_trajectory.jsonl').read_bytes()
            new_source = torch.eye(4); new_source[0, 3] = .2
            inserted = tracking.active_for_insertion(4, new_source)
            torch.testing.assert_close(inserted, torch.tensor([[0., -1., 0., .01],
                [1., 0., 0., .2], [0., 0., 1., 0.], [0., 0., 0., 1.]]))
            torch.testing.assert_close(new_source[:3, 3], torch.tensor([.2, 0., 0.]))
            self.assertEqual(Path(output, 'refined_trajectory.jsonl').read_bytes(), before)
            self.assertEqual(reply['source_c2w'], torch.eye(4).tolist())
            tracking.close()

    def test_genuine_solver_exception_propagates_and_marks_journal_failed(self):
        module = self.tracking_module()
        with tempfile.TemporaryDirectory() as output:
            tracking = module.CausalMapTracking(output, {'device': 'cpu'})
            tracking.observe_mapping([1], 3, static_gaussians=1, dynamic_gaussians=0)
            def fail(_): raise RuntimeError('native renderer failure')
            with self.assertRaisesRegex(RuntimeError, 'native renderer failure'):
                tracking.refine(self.make_request(4), fail)
            tracking.close()
            metadata = json.loads(Path(output, 'refined_metadata.json').read_text())
            self.assertEqual(metadata['status'], 'failed')


class CausalMapBackendTests(unittest.TestCase):
    def backend(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.device = torch.device('cpu')
        backend.options = {'causal_pose_iterations': 15}
        backend.pose_window = backend.prebirth_pose_iterations = 0
        backend.nonrigid_evidence = backend.bidirectional_score = False
        backend.config = {'Training': {'lr': {'cam_rot_delta': .003, 'cam_trans_delta': .001}}}
        backend.gaussians = CpuMap(); backend.gaussians.nframes = 20
        backend.gaussians.gmm_opacity = torch.nn.Parameter(torch.tensor([.2, .4]))
        backend.gaussians.gmm_rotation = torch.nn.Parameter(torch.tensor([.3, .5]))
        backend.gaussians.optimizer.add_param_group({'params': [backend.gaussians.gmm_opacity,
            backend.gaussians.gmm_rotation]})
        (backend.gaussians.gmm_opacity.square().sum() + backend.gaussians.gmm_rotation.square().sum()).backward()
        backend.gaussians.optimizer.step()
        backend.viewpoints = {1: camera(1)}
        backend.pipeline_params, backend.background = None, torch.zeros(3)
        backend.def_pix, backend.pix_ones = torch.tensor([42.]), torch.tensor([43.])
        return backend

    def test_temporary_query_has_real_camera_gradients_and_preserves_map_adam_and_old_camera(self):
        backend = self.backend()
        self.assertTrue(hasattr(backend, 'refine_causal_pose'), 'frozen per-input solver is missing')
        from src.utils.camera_utils import Camera
        source = torch.eye(4)
        view = Camera(8, torch.full((3, 20, 20), .5), torch.ones(20, 20).numpy(), source,
            torch.eye(4), 20., 20., 10., 10., 1., 1., 20, 20, device='cpu')
        view.update_RT(torch.eye(3), torch.zeros(3))
        params = [p for g in backend.gaussians.optimizer.param_groups for p in g['params']]
        values = [p.detach().clone() for p in params]
        grads = [p.grad.clone() if p.grad is not None else None for p in params]
        state = copy.deepcopy(backend.gaussians.optimizer.state_dict())
        old_pose, old_source = backend.viewpoints[1].w2c.clone(), backend.viewpoints[1].source_w2c.clone()
        old_exposure = (backend.viewpoints[1].exposure_a.clone(), backend.viewpoints[1].exposure_b.clone())
        parameter_ids = [id(p) for p in params]
        def render(v, model, *args, **kwargs):
            self.assertFalse(any(p.requires_grad for p in params))
            self.assertEqual(v.uid, 8)
            self.assertEqual(v.exposure_a.item(), 0.)
            return translated_render(v, model)
        with patch('src.flow_droid.mapping.flow4d_backend.render', render):
            selected, diagnostic = backend.refine_causal_pose(8, view, view.original_image,
                torch.ones(20, 20), torch.zeros(20, 20))
        self.assertEqual(diagnostic['status'], 'optimized')
        self.assertEqual(diagnostic['updates'], 15)
        self.assertGreater(float(selected[0, 3]), .005)
        torch.testing.assert_close(view.T, torch.zeros(3))
        torch.testing.assert_close(backend.viewpoints[1].w2c, old_pose)
        torch.testing.assert_close(backend.viewpoints[1].source_w2c, old_source)
        torch.testing.assert_close(backend.viewpoints[1].exposure_a, old_exposure[0], atol=0, rtol=0)
        torch.testing.assert_close(backend.viewpoints[1].exposure_b, old_exposure[1], atol=0, rtol=0)
        self.assertEqual([id(p) for g in backend.gaussians.optimizer.param_groups for p in g['params']], parameter_ids)
        torch.testing.assert_close(backend.def_pix, torch.tensor([42.]))
        torch.testing.assert_close(backend.pix_ones, torch.tensor([43.]))
        for before, after, grad in zip(values, params, grads):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
            if grad is not None: torch.testing.assert_close(grad, after.grad, atol=0, rtol=0)
        for key, before in state['state'].items():
            for name, value in before.items():
                torch.testing.assert_close(value, backend.gaussians.optimizer.state_dict()['state'][key][name])
        self.assertEqual(list(backend.viewpoints), [1])

    def test_invalid_map_optimizer_falls_back_without_render(self):
        backend = self.backend()
        self.assertTrue(hasattr(backend, 'refine_causal_pose'), 'frozen per-input solver is missing')
        backend.gaussians.optimizer = None
        with patch('src.flow_droid.mapping.flow4d_backend.render', side_effect=AssertionError('unsafe render')):
            pose, diagnostic = backend.refine_causal_pose(8, camera(8), torch.full((3, 20, 20), .5),
                torch.ones(20, 20), torch.zeros(20, 20))
        self.assertEqual(diagnostic['fallback'], 'unsupported_map_optimizer')
        torch.testing.assert_close(pose, torch.eye(4))


class CausalMapValidationTests(unittest.TestCase):
    def test_options_validate_before_native_construction_and_disabled_is_compatible(self):
        from src.flow_droid.mapping.u2d_runtime import validate_config, validate_flow4d_refinement
        for value in (-1, True, 1.5, float('nan'), None, '15'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_flow4d_refinement({'causal_pose_iterations': value})
        validate_config({'mapping': {}})
        for config in (
            {'mapping': {'flow4d': {'causal_pose_iterations': 15}}},
            {'tracking': {'causal_tracking': True}, 'mapping': {'enable': True, 'backend': 'other',
                'flow4d': {'causal_pose_iterations': 15}}}):
            with self.subTest(config=config), self.assertRaises(ValueError): validate_config(config)
        for incompatible in ('prebirth_pose_iterations', 'geometric_pose_window', 'pose_window', 'pose_feedback'):
            with self.subTest(option=incompatible), self.assertRaises(ValueError):
                validate_flow4d_refinement({'causal_pose_iterations': 15, incompatible: 1})


class CausalMapWiringTests(unittest.TestCase):
    def run_tracker(self, output, iterations=15, *, failing_frame=None):
        from src.tracker import Tracker
        from src.trajectory_filler import PoseTrajectoryFiller
        from test_flow_initialization import CpuStream, CpuVideo
        stream = CpuStream()
        cfg = {'device': 'cpu', 'debug': False, 'scene': 'test', 'data': {'output': output},
            'mapping': {'enable': True, 'backend': 'flow4d', 'full_resolution': False,
                'flow4d': {'causal_pose_iterations': iterations, 'observation_stride': 2},
                'uncertainty_params': {'activate': False}},
            'tracking': {'causal_tracking': True, 'depth_prior': 'sensor',
                'force_keyframe_every_n_frames': 0,
                'uncertainty_params': {'activate': False, 'visualize': False},
                'motion_filter': {'thresh': 2.5}, 'frontend': {'window': 5, 'enable_online_ba': False},
                'backend': {'ba_freq': 20}}}
        video = CpuVideo(cfg, output)
        video.uncertainties = torch.zeros(10, 10, 10)
        def motion_update(*args):
            return None, torch.full((1, 1, 10, 10, 2), 0. if stream.current_frame == 3 else 10.), None
        net = SimpleNamespace(fnet=lambda images: torch.zeros(1, 1, 128, 10, 10),
            cnet=lambda images: torch.zeros(1, 1, 256, 10, 10), update=motion_update)
        events, requests, scratch = [], [], {}
        class Frontend:
            warmup, is_initialized = 3, False
            def __call__(self, force, writer):
                frame = stream.current_frame
                if frame == 4: video.counter.value -= 1
                self.is_initialized = frame >= 2
                last = video.counter.value - 1
                if int(video.timestamp[last]) == frame:
                    video.poses[last] = torch.tensor([0., .02 * frame, 0., 0., 0., 0., 1.])
                    video.uncertainties[last] = .1 * (frame + 1)
                video.poses[video.counter.value] = torch.tensor([-.3, .4, .5, 0., 0., 0., 1.])
                if frame in (3, 4): scratch[frame] = video.uncertainties[video.counter.value].clone()
            def initialize_second_stage(self, writer):
                events.append(('second_stage', stream.current_frame))
        class Graph:
            def __init__(self, target, update, device): self.video = target
            def add_factors(self, *args): pass
            def update(self, first, end, **options):
                if stream.current_frame == failing_frame: raise RuntimeError('injected causal failure')
                self.video.poses[first] = torch.tensor([0., .02 * stream.current_frame, 0., 0., 0., 0., 1.])
        class Pipe:
            reply = None
            def send(self, message):
                kind = message.get('type', 'end' if message.get('end') else 'map')
                events.append((kind, message.get('frame_id', message.get('timestamp'))))
                if kind == 'refine_frame':
                    requests.append(message)
                    self.reply = {'type': 'refine_frame_done', 'frame_id': message['frame_id']}
                elif kind == 'map': self.reply = 'continue'
            def recv(self):
                reply, self.reply = self.reply, None
                return reply
        filler = PoseTrajectoryFiller(cfg, net, video, SimpleNamespace(), device='cpu')
        filler.uncertainty_aware = True
        slam = SimpleNamespace(cfg=cfg, droid_net=net, video=video, verbose=False,
            save_dir=output, traj_filler=filler, printer=SimpleNamespace(update_pbar=lambda: None))
        with patch('src.tracker.Frontend', return_value=Frontend()), \
             patch('src.tracker.Backend', return_value=SimpleNamespace()), \
             patch('src.motion_filter.CorrBlock', return_value=lambda coords: None), \
             patch('src.trajectory_filler.FactorGraph', Graph), \
             patch.object(torch.Tensor, 'cuda', lambda tensor, *args, **kwargs: tensor), \
             patch('torch.cuda.synchronize'):
            tracker = Tracker(slam, Pipe(), SimpleNamespace(add_text=lambda *args: None))
            if failing_frame is None: tracker.run(stream)
            else:
                with self.assertRaisesRegex(RuntimeError, 'injected causal failure'): tracker.run(stream)
        rows = [json.loads(row) for row in Path(output, 'causal_trajectory.jsonl').read_text().splitlines()]
        return SimpleNamespace(events=events, requests=requests, video=video, rows=rows, scratch=scratch)

    def test_every_input_refines_after_source_before_same_frame_map_and_captures_scratch_mask(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output)
        self.assertEqual(result.events, [('refine_frame', 0), ('refine_frame', 1),
            ('second_stage', 2), ('refine_frame', 2), ('map', 2), ('refine_frame', 3),
            ('refine_frame', 4), ('refine_frame', 5), ('map', 5), ('refine_frame', 6), ('map', 6), ('end', None)])
        self.assertEqual([r['frame_id'] for r in result.requests], list(range(7)))
        for request, row in zip(result.requests, result.rows):
            self.assertEqual(request['source_status'], row['status'])
            if row['c2w'] is not None:
                torch.testing.assert_close(request['source_c2w'], torch.tensor(row['c2w']), atol=1e-7, rtol=0)
        torch.testing.assert_close(result.requests[2]['uncertainty'], torch.full((10, 10), .3))
        torch.testing.assert_close(result.requests[3]['uncertainty'], torch.full((10, 10), .5997003))
        torch.testing.assert_close(result.requests[4]['uncertainty'], torch.full((10, 10), .8994006))
        torch.testing.assert_close(result.video.uncertainties[3], torch.full((10, 10), .6))
        self.assertIsNone(result.requests[0]['source_c2w'])
        self.assertIsNone(result.requests[0]['uncertainty'])

    def test_disabled_mode_keeps_legacy_mapping_order_and_identical_causal_sources(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            enabled = self.run_tracker(first)
            disabled = self.run_tracker(second, 0)
        self.assertEqual(disabled.requests, [])
        self.assertEqual(disabled.events, [('second_stage', 2), ('map', 2), ('map', 5), ('map', 6), ('end', None)])
        self.assertEqual([r['c2w'] for r in enabled.rows], [r['c2w'] for r in disabled.rows])
        torch.testing.assert_close(enabled.video.poses, disabled.video.poses, atol=0, rtol=0)

    def test_causal_failure_has_one_failed_refinement_without_invented_pose(self):
        with tempfile.TemporaryDirectory() as output:
            result = self.run_tracker(output, failing_frame=3)
        self.assertEqual([r['frame_id'] for r in result.requests], [0, 1, 2, 3])
        self.assertEqual(result.requests[-1]['source_status'], 'failed')
        self.assertIsNone(result.requests[-1]['source_c2w'])
        self.assertEqual(result.rows[-1]['status'], 'failed')

    def test_mapper_dispatches_typed_requests_before_legacy_indexing_and_updates_revision_horizon(self):
        from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
        self.assertTrue(hasattr(Flow4DMapper, '_refine_frame'), 'typed mapper request dispatch is missing')
        from src.flow_droid.mapping.causal_tracking import CausalMapTracking, refinement_request
        mapper = Flow4DMapper.__new__(Flow4DMapper)
        mapper.device, mapper.observation_stride, mapper.pose_feedback = torch.device('cpu'), 0, False
        mapper.frame_idxs, mapper.video_idxs, mapper.extra_observations = [], [], {}
        mapper.observation_journal = None
        mapper.video = SimpleNamespace()
        mapper.reader = SimpleNamespace(poses=None)
        class Reader:
            poses = None
            def __len__(self): return 8
        mapper.reader = Reader()
        mapper.backend = SimpleNamespace(viewpoints={}, options={}, gaussians=SimpleNamespace(dygs=torch.tensor([False, True])),
            save=lambda *args: None, evaluate=lambda *args, **kw: None)
        mapper.gaussians = mapper.backend.gaussians
        messages = []
        for frame in range(8):
            messages += [refinement_request(frame, 'warmup' if frame < 2 else 'tracked_keyframe',
                None if frame < 2 else torch.eye(4), [], torch.zeros(20, 20)),
                {'end': False, 'just_initialized': frame == 0, 'video_idx': frame, 'timestamp': frame}]
        messages.append({'end': True, 'just_initialized': False})
        acknowledgements, map_events, captured = [], [], []
        mapper.pipe = SimpleNamespace(recv=lambda: messages.pop(0), send=acknowledgements.append)
        mapper._release_unused_cuda_cache = lambda: None
        def map_node(index, snapshot):
            self.assertIsNotNone(snapshot, 'causal refinement needs owned revisions even without observation stride')
            map_events.append((index, snapshot.available_frame))
            mapper.backend.viewpoints[index] = camera(index)
            mapper.frame_idxs.append(index); mapper.video_idxs.append(index)
        mapper._map = map_node
        def snapshot(video, indices, available, device):
            captured.append(available)
            return SimpleNamespace(available_frame=available)
        with tempfile.TemporaryDirectory() as output:
            mapper.causal_tracking = CausalMapTracking(output, {'device': 'cpu'})
            mapper._refine_frame = lambda request: (torch.eye(4), {'status': 'unchanged', 'fallback': None, 'updates': 15})
            with patch('torch.cuda.device', return_value=nullcontext()), \
                 patch('src.flow_droid.mapping.delayed.capture_snapshot', snapshot):
                mapper._run()
            mapper.causal_tracking.close()
            rows = [json.loads(row) for row in Path(output, 'refined_trajectory.jsonl').read_text().splitlines()]
            metadata = json.loads(Path(output, 'refined_metadata.json').read_text())
        typed = [reply for reply in acknowledgements if isinstance(reply, dict)]
        self.assertEqual([reply['frame_id'] for reply in typed], list(range(8)))
        self.assertEqual([row['map_information_horizon'] for row in rows], [None] * 6 + [5, 6])
        self.assertEqual([row['map_version'] for row in rows], [0] * 6 + [1, 2])
        self.assertEqual(map_events[:3], [(0, 5), (1, 6), (2, 7)])
        self.assertEqual(metadata['status'], 'complete')
        self.assertEqual(len(rows), 8)  # End-tail maps never append retroactive refinement rows.


class CausalMapOwnershipTests(unittest.TestCase):
    def test_source_fallback_is_exact_identity_correction_for_a_rotated_nonidentity_pose(self):
        from src.flow_droid.mapping.causal_tracking import CausalMapTracking, refinement_request
        pose = torch.tensor([[.6, -.8, 0., .24], [.8, .6, 0., -.71],
                             [0., 0., 1., .53], [0., 0., 0., 1.]])
        mapper_source = pose.clone(); mapper_source[:3, 3] *= 3
        with tempfile.TemporaryDirectory() as output:
            tracking = CausalMapTracking(output, {'device': 'cpu'})
            tracking.refine(refinement_request(3, 'tracked_local', pose, [1, 2], torch.zeros(20, 20)),
                            lambda _: self.fail('empty map solve'))
            torch.testing.assert_close(tracking.active_for_insertion(3, mapper_source),
                                       mapper_source, atol=0, rtol=0)
            tracking.close()

    def test_actual_backend_fallback_after_improvement_keeps_source_and_records_updates(self):
        backend = CausalMapBackendTests().backend()
        from src.utils.camera_utils import Camera
        view = Camera(8, torch.full((3, 20, 20), .5), torch.ones(20, 20).numpy(), torch.eye(4),
            torch.eye(4), 20., 20., 10., 10., 1., 1., 20, 20, device='cpu')
        view.update_RT(torch.eye(3), torch.zeros(3))
        count = 0
        def render(v, model, *args, **kwargs):
            nonlocal count
            count += 1
            package = translated_render(v, model)
            if count >= 7: package['opacity'] *= .1  # Real earlier steps already improved the camera.
            return package
        with patch('src.flow_droid.mapping.flow4d_backend.render', render):
            selected, diagnostic = backend.refine_causal_pose(8, view, view.original_image,
                torch.ones(20, 20), torch.zeros(20, 20))
        torch.testing.assert_close(selected, torch.eye(4), atol=0, rtol=0)
        self.assertEqual(diagnostic['fallback'], 'lost_static_support')
        self.assertGreater(diagnostic['updates'], 0)
        self.assertGreater(diagnostic['active_w2c_after'][0][3], 0.)
        self.assertEqual(diagnostic['support_pixels'], 400)

    def test_actual_mapper_insertion_separates_causal_source_mapper_source_and_transported_active(self):
        from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
        from src.flow_droid.mapping.causal_tracking import CausalMapTracking, refinement_request
        mapper = Flow4DMapper.__new__(Flow4DMapper)
        mapper.device, mapper.projection, mapper.observation_journal = torch.device('cpu'), torch.eye(4), None
        class Reader:
            fx = fy = 20.; cx = cy = 10.; fovx = fovy = 1.; H_out = W_out = 20
            def __getitem__(self, frame):
                return frame, torch.full((1, 3, 20, 20), .5), torch.ones(20, 20), None
        mapper.reader, mapper.backend = Reader(), CausalMapBackendTests().backend()
        inserted = []
        def step(frame, view, rgb, depth, uncertainty):
            new = mapper.backend._camera(frame, view, rgb, depth, uncertainty)
            mapper.backend.viewpoints[frame] = new
            inserted.append(new)
            return {'prebirth_pose': {'status': 'disabled'}}
        mapper.backend.step = step
        active = torch.tensor([[0., -1., 0., .01], [1., 0., 0., 0.],
                               [0., 0., 1., 0.], [0., 0., 0., 1.]])
        with tempfile.TemporaryDirectory() as output:
            mapper.causal_tracking = CausalMapTracking(output, {'device': 'cpu'})
            mapper.causal_tracking.observe_mapping([1], 3, static_gaussians=1, dynamic_gaussians=0)
            mapper.causal_tracking.refine(refinement_request(4, 'tracked_local', torch.eye(4), [1, 2], torch.zeros(20, 20)),
                lambda _: (active, {'status': 'optimized', 'fallback': None, 'updates': 15}))
            original = Path(output, 'refined_trajectory.jsonl').read_bytes()
            source = torch.eye(4); source[0, 3] = .2
            compatible = mapper._map_node(4, source, torch.zeros(20, 20),
                SimpleNamespace(available_frame=10), kind='keyframe')
            torch.testing.assert_close(inserted[0].source_w2c, source, atol=0, rtol=0)
            torch.testing.assert_close(inserted[0].causal_source_w2c, torch.eye(4), atol=0, rtol=0)
            torch.testing.assert_close(inserted[0].w2c, torch.tensor([[0., -1., 0., .01],
                [1., 0., 0., .2], [0., 0., 1., 0.], [0., 0., 0., 1.]]))
            torch.testing.assert_close(compatible.T, torch.tensor([.2, 0., 0.]))
            self.assertEqual(Path(output, 'refined_trajectory.jsonl').read_bytes(), original)
            mapper.causal_tracking.close()

    def test_incomplete_journal_and_unsupported_solve_have_explicit_failure_reasons(self):
        from src.flow_droid.mapping.causal_tracking import CausalMapTracking, refinement_request
        with tempfile.TemporaryDirectory() as output:
            tracking = CausalMapTracking(output, {'device': 'cpu'})
            tracking.observe_mapping([1], 2, static_gaussians=1, dynamic_gaussians=0)
            request = refinement_request(3, 'tracked_local', torch.eye(4), [1, 2], torch.zeros(20, 20))
            row = tracking.refine(request,
                lambda _: (torch.eye(4), {'status': 'disabled', 'fallback': None, 'updates': 0}))
            self.assertEqual(row['refinement']['fallback'], 'unsupported_camera_solve')
            with self.assertRaisesRegex(ValueError, 'incomplete'): tracking.finish(4)
            tracking.close()
            self.assertEqual(json.loads(Path(output, 'refined_metadata.json').read_text())['status'], 'failed')


class CausalSnapshotSynchronizationTests(unittest.TestCase):
    def test_causal_owned_snapshot_synchronizes_even_when_observation_stride_is_zero(self):
        from src.tracker import Tracker
        tracker = Tracker.__new__(Tracker)
        tracker.cfg = {'mapping': {'backend': 'flow4d', 'flow4d': {'causal_pose_iterations': 15, 'observation_stride': 0}}}
        tracker.device = 'cuda:3'
        events = []
        tracker.pipe = SimpleNamespace(send=lambda message: events.append('send'))
        with patch('torch.cuda.synchronize', side_effect=lambda device: events.append(('sync', device))):
            tracker._send_mapping({'end': False})
        self.assertEqual(events, [('sync', 'cuda:3'), 'send'])


class CombinedFailureFinalizationTests(unittest.TestCase):
    def test_map_only_source_failure_survives_secondary_refinement_delivery_failure(self):
        from src.tracker import Tracker
        tracker = Tracker.__new__(Tracker)
        tracker.cfg, tracker.video = {'device': 'cpu'}, SimpleNamespace()
        tracker.causal_filler, tracker.causal_pose_iterations = object(), 15
        tracker._last_refinement_sent, tracker.flow_initializer = -1, None
        def fail_source(stream):
            tracker.pose_journal.begin_frame(0)
            raise RuntimeError('original map-only source failure')
        def fail_delivery(*args, **kwargs):
            raise RuntimeError('secondary refinement delivery failure')
        tracker._run, tracker._refine_source = fail_source, fail_delivery
        with tempfile.TemporaryDirectory() as output:
            tracker.output = output
            with self.assertRaisesRegex(RuntimeError, 'secondary refinement delivery failure'):
                tracker.run(None)
            rows = [json.loads(row) for row in Path(output, 'causal_trajectory.jsonl').read_text().splitlines()]
            metadata = json.loads(Path(output, 'causal_metadata.json').read_text())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['status'], 'failed')
        self.assertIsNone(rows[0]['c2w'])
        self.assertEqual(rows[0]['error'], 'original map-only source failure')
        self.assertNotIn('flow_initialization', rows[0])
        self.assertEqual(metadata['status'], 'failed')

    def test_flow_failure_record_is_finalized_even_if_failed_refinement_delivery_breaks(self):
        from src.tracker import Tracker
        tracker = Tracker.__new__(Tracker)
        tracker.cfg, tracker.video = {'device': 'cpu'}, SimpleNamespace()
        tracker.causal_filler, tracker.causal_pose_iterations = object(), 15
        tracker._last_refinement_sent = -1
        tracker.flow_initializer = SimpleNamespace(pending={'frame_id': 0, 'report': {'status': 'failed'}})
        def fail_source(stream):
            tracker.pose_journal.begin_frame(0)
            raise RuntimeError('injected source failure')
        def fail_delivery(*args, **kwargs): raise RuntimeError('injected delivery failure')
        tracker._run, tracker._refine_source = fail_source, fail_delivery
        with tempfile.TemporaryDirectory() as output:
            tracker.output = output
            with patch('src.tracker.flush_localization_events'), self.assertRaisesRegex(RuntimeError, 'delivery failure'):
                tracker.run(None)
            rows = [json.loads(row) for row in Path(output, 'causal_trajectory.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['error'], 'injected source failure')
        self.assertIn('flow_initialization', rows[0])
        self.assertEqual(rows[0]['flow_initialization']['final_pose_source'], 'failed')


if __name__ == '__main__':
    unittest.main()
