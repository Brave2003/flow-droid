import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch


class MotionMaskTests(unittest.TestCase):
    def test_replay_inherits_original_time_horizon_instead_of_full_dataset_length(self):
        from pathlib import Path
        from scripts.replay_flow4d import replay_frame_limit
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'cfg.yaml').write_text('max_frames: 140\n')
            self.assertEqual(replay_frame_limit(Path(directory,'video.npz'),None),140)
            self.assertEqual(replay_frame_limit(Path(directory,'video.npz'),100),100)

    def test_fixed_replay_uses_droid_poses_and_measured_depth(self):
        from scripts.replay_flow4d import replay_observations
        class Reader:
            def __len__(self): return 6
            def __getitem__(self,frame):
                return frame,torch.ones(1,3,2,2),torch.ones(2,2)*2,torch.eye(4)*99
        c2w=np.eye(4,dtype=np.float32)[None]
        c2w[0,0,3]=.3
        video={'timestamps':np.array([5]),'poses':c2w,
               'uncertainties':np.ones((1,2,2),np.float32)*.9,
               'mono_disps':np.ones((1,2,2),np.float32)*99}
        frame,rgb,depth,w2c,u=next(replay_observations(video,Reader()))
        self.assertEqual(frame,5)
        self.assertEqual(float(depth.mean()),2.)
        self.assertAlmostEqual(float(w2c[0,3]),-.3,places=6)
        self.assertAlmostEqual(float(u.mean()),.9,places=6)

    def test_replay_rejects_live_observation_stride_before_gpu_setup(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            cfg = Path(directory, 'cfg.yaml')
            cfg.write_text(yaml.safe_dump({'mapping': {'backend': 'flow4d',
                'flow4d': {'observation_stride': 4}}}))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            result = subprocess.run([sys.executable, 'scripts/replay_flow4d.py',
                '--config', str(cfg), '--video', str(Path(directory, 'missing.npz')),
                '--output', str(Path(directory, 'output'))], capture_output=True,
                text=True, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('observation_stride', result.stderr)
            self.assertIn('archive', result.stderr)
            self.assertFalse(Path(directory, 'output').exists())

    def test_replay_rejects_invalid_stored_frame_order_and_range(self):
        from scripts.replay_flow4d import replay_observations
        class Reader:
            def __len__(self): return 5
            def __getitem__(self, frame):
                return frame, torch.ones(1,3,2,2), torch.ones(2,2), torch.eye(4)
        for ids, count in (([], 0), ([1, 1], 2), ([3, 1], 2), ([1, 5], 2),
                           ([1, 2.5], 2), ([1, 3], 1)):
            video = {'timestamps': np.array(ids), 'poses': np.tile(np.eye(4), (count,1,1)),
                     'uncertainties': np.ones((count,2,2))}
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                list(replay_observations(video, Reader()))

    def test_replay_manifest_records_stored_frames_pose_source_and_startup_script_hash(self):
        import contextlib
        import hashlib
        import json
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from scripts import replay_flow4d
        class Reader:
            fx = fy = cx = cy = fovx = fovy = 1
            H_out = W_out = 2
            rectify_depth_for_sensor = False
            poses = 'evaluation-only ground truth'
            def __len__(self): return 6
            def __getitem__(self, frame):
                return frame, torch.ones(1,3,2,2), torch.ones(2,2)*2, torch.eye(4)*99
        class Camera:
            def __init__(self, *args, **kwargs): pass
            def update_RT(self, *args): pass
        class Backend:
            def __init__(self, options, device, output, nframes):
                self.viewpoints = {}
                self.gaussians = SimpleNamespace(nframes=nframes)
            def step(self, frame, camera, rgb, depth, u):
                self.viewpoints[frame] = camera
            def save(self, *args): changed[0] = True
            def evaluate(self, *args, **kwargs): pass
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            video = directory/'video.npz'
            np.savez(video, timestamps=np.array([1,4]),
                     poses=np.tile(np.eye(4), (2,1,1)), uncertainties=np.ones((2,2,2)))
            cfg = {'mapping': {'backend': 'flow4d', 'flow4d': {}}, 'device': 'cpu'}
            output = directory/'output'
            changed = [False]
            original_read = Path.read_bytes
            script = Path(replay_flow4d.__file__)
            startup_hash = hashlib.sha256(original_read(script)).hexdigest()
            def read_bytes(path):
                if path == script and changed[0]: return b'edited after startup'
                return original_read(path)
            args = ['replay_flow4d.py', '--config', 'unused', '--video', str(video),
                    '--output', str(output), '--pose-provenance', 'supplied fixture poses']
            with patch.object(sys, 'argv', args), \
                 patch('src.config.load_config', return_value=cfg), \
                 patch('src.config.save_config'), \
                 patch('src.flow_droid.mapping.u2d_runtime.validate_config'), \
                 patch('src.flow_droid.mapping.u2d_runtime.validate_output'), \
                 patch('src.utils.common.setup_seed'), \
                 patch('src.utils.datasets.get_dataset', return_value=Reader()), \
                 patch('src.utils.camera_utils.Camera', Camera), \
                 patch('src.flow_droid.mapping.flow4d_backend.Flow4DBackend', Backend), \
                 patch('src.flow_droid.mapping.flow4d_mapper.projection_for_dataset', return_value=torch.eye(4)), \
                 patch('torch.cuda.device', return_value=contextlib.nullcontext()), \
                 patch('torch.cuda.max_memory_allocated', return_value=0), \
                 patch.object(Path, 'read_bytes', read_bytes):
                replay_flow4d.main()
                changed[0] = False
                sys.argv = args[:-2]
                sys.argv[sys.argv.index('--output')+1] = str(directory/'default-output')
                replay_flow4d.main()
            default_manifest = json.loads((directory/'default-output'/'replay_manifest.json').read_text())
            self.assertEqual(default_manifest['pose_provenance'], 'unknown')
            manifest = json.loads((output/'replay_manifest.json').read_text())
            self.assertEqual(manifest['replayed_frame_ids'], [1,4])
            self.assertEqual(manifest['pose_provenance'], 'supplied fixture poses')
            self.assertEqual(manifest['script_sha256'], startup_hash)
            self.assertFalse(manifest['dataset_ground_truth_poses_used_for_mapping'])
            self.assertIsNone(manifest['archive_ground_truth_poses_used'])
            self.assertIn('unknown', manifest['ground_truth_usage'])
            self.assertEqual(manifest['map_depth_source'], 'measured_rgbd')

    def test_dataset_projection_keeps_focal_length_and_principal_point_distinct(self):
        from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
        reader = SimpleNamespace(fx=20.,fy=24.,cx=8.,cy=6.,W_out=16,H_out=12)
        projection = projection_for_dataset(reader)
        self.assertAlmostEqual(float(projection[0,0]),2.5)
        self.assertAlmostEqual(float(projection[1,1]),4.)

    def test_reference_profile_requires_original_frontend_and_own_output(self):
        from src.flow_droid.mapping.u2d_runtime import validate_config, validate_output
        cfg = {'mapping':{'enable':True,'backend':'flow4d','flow4d':{}},
               'tracking':{'uncertainty_params':{'activate':False}}}
        with self.assertRaises(ValueError):
            validate_config(cfg)
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            Path(directory,'cfg.yaml').write_text('old run')
            with self.assertRaises(FileExistsError):
                validate_output(cfg,directory)

    def test_original_static_true_motion_mask_polarity(self):
        from src.flow_droid.mapping.flow4d_backend import static_motion_mask
        result = static_motion_mask(torch.tensor([[.1,.9],[.7,float('nan')]]), (2,2))
        torch.testing.assert_close(result, torch.tensor([[True,False],[True,False]]))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA reference renderer required')
class ReferenceBackendTests(unittest.TestCase):
    def test_nonrigid_evidence_cache_revision_checkpoint_and_refinement(self):
        from pathlib import Path
        import hashlib
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        calls = []
        def flow(a, b):
            calls.append(1)
            return torch.zeros_like(a[:2])
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as restored:
            backend = Flow4DBackend(dict(init_iterations=1, iterations=1, refine_iterations=1,
                                         pcd_downsample_init=1, pcd_downsample=1,
                                         nonrigid_evidence=True, save_images=False),
                                    'cuda', directory, nframes=30, flow_estimator=flow)
            evidence_source = Path('src/flow_droid/mapping/nonrigid_evidence.py')
            self.assertEqual(backend.source_hashes[str(evidence_source)],
                             hashlib.sha256(evidence_source.read_bytes()).hexdigest())
            rgb = torch.ones(3, 16, 16, device='cuda') * .5
            depth = torch.ones(16, 16, device='cuda')
            u0 = depth * .1
            u0[:, 8:] = .9
            backend.step(0, camera(), rgb, depth, u0)
            self.assertTrue(torch.equal(backend.viewpoints[0].motion_mask, u0 <= .7))
            backend.step(1, camera(), rgb, depth * 1.1, depth * .1)
            self.assertEqual(len(calls), 2)
            cur = backend.viewpoints[1]
            self.assertTrue(bool((cur.nonrigid_evidence == 2).any()))
            saved_mask = cur.motion_mask.clone()
            backend.update_evidence_uncertainty(1, depth * .1)
            self.assertTrue(torch.equal(cur.motion_mask, saved_mask))
            backend.refresh_revised_evidence(2)
            self.assertEqual(len(calls), 2)
            backend.save()
            restored_map = load_map(Path(directory) / 'flow4d_map.pt', restored, 'cuda',
                                    trainable=True, flow_estimator=flow)
            restored_cur = restored_map.viewpoints[1]
            self.assertTrue(torch.equal(restored_cur.motion_mask, cur.motion_mask))
            self.assertTrue(torch.equal(restored_cur.nonrigid_evidence, cur.nonrigid_evidence))
            self.assertEqual(restored_cur.evidence_anchor, cur.evidence_anchor)
            self.assertEqual(len(restored_map.gaussians._delta_xyz), len(backend.gaussians._delta_xyz))
            restored_map.color_refinement()
            self.assertTrue(torch.equal(restored_cur.motion_mask, cur.motion_mask))

    def test_pruning_last_dynamic_row_keeps_empty_temporal_parameters_aligned(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=2,pcd_downsample_init=1),
                                  'cuda',directory,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            depth=torch.ones(16,16,device='cuda'); u=depth*.1;u[:,8:]=.9
            backend.step(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
            gs=backend.gaussians
            prune=gs.dygs.clone()
            gs.prune_points(prune,torch.ones(int(prune.sum()),dtype=torch.bool,device='cuda'))
            self.assertEqual(len(gs._delta_xyz[0]),0)
            self.assertEqual(len(gs._gmm_logits),0)
            self.assertEqual(len(gs._rot_quat),0)
            self.assertTrue(bool(backend.render(0)['render'].isfinite().all()))

    def test_missing_depth_frame_reports_null_supported_metrics_and_saves(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=2,save_images=False),
                                  'cuda',directory,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            depth=torch.ones(16,16,device='cuda'); rgb=torch.ones(3,16,16,device='cuda')*.5
            backend.step(0,camera(),rgb,depth,depth*.1)
            backend.step(1,camera(),rgb,depth*0,depth*.1)
            metrics=backend.evaluate('before_refine')
            self.assertIsNone(metrics['frames'][1]['depth_l1_raw'])
            self.assertIsNone(metrics['frames'][1]['psnr'])
            self.assertEqual(metrics['frames'][1]['valid_depth_pixels'],0)
            backend.save()
            self.assertTrue((backend.output/'flow4d_map.pt').is_file())

    def test_reference_knn_motion_smoothing_preserves_uniform_translation(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=2), 'cuda',directory,
                                  nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            points=torch.rand(32,3,device='cuda')
            motion=torch.ones_like(points)*.1
            smooth=backend.smooth_deformation_knn_radius(points,motion,k=16,r_max=.2)
            torch.testing.assert_close(smooth,motion,atol=1e-5,rtol=0)

    def test_single_new_surface_point_has_finite_initial_scale(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=1,pcd_downsample_init=1),
                                   'cuda',directory,nframes=30,
                                   flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            view=camera()
            view.original_image=torch.ones(3,16,16,device='cuda')*.5
            view.exposure_a=torch.zeros(1,device='cuda')
            view.exposure_b=torch.zeros(1,device='cuda')
            depth=np.zeros((16,16),np.float32)
            depth[8,8]=1.
            view.depth=depth
            points=backend.gaussians.create_pcd_from_image(view,init=True,depthmap=depth)
            self.assertEqual(len(points[0]),1)
            self.assertTrue(bool(points[2].isfinite().all()))

    def test_historical_pose_revision_applies_common_gauge_once(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.u2d_geometry import project
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=1,iterations=2,pcd_downsample_init=4,
                                        save_images=False), 'cuda',directory,nframes=30,
                                    flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            rgb = torch.ones(3,16,16,device='cuda')*.5
            depth = torch.ones(16,16,device='cuda')
            u = depth*.1
            u[:,8:] = .9
            for frame in (0,1):
                backend.step(frame,camera(),rgb,depth,u)
            before=[]
            for frame in (0,1):
                xyz=backend.gaussians.get_mapped_means3D(frame).detach()
                before.append(project(xyz,backend.viewpoints[frame])[0].clone())
            revised=torch.eye(4,device='cuda')
            revised[0,3]=.1
            backend.revise_pose(0,revised)
            backend.revise_pose(1,revised)
            for frame in (0,1):
                after=project(backend.gaussians.get_mapped_means3D(frame),backend.viewpoints[frame])[0]
                torch.testing.assert_close(after,before[frame],atol=1e-4,rtol=0)

    def test_render_backpropagates_to_both_static_and_dynamic_xyz(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=1, iterations=2,
                                        pcd_downsample_init=1, save_images=False),
                                   'cuda',directory,nframes=30,
                                   flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            depth = torch.ones(16,16,device='cuda')
            u = depth*.1
            u[:,8:] = .9
            backend.step(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
            backend.gaussians.optimizer.zero_grad(set_to_none=True)
            result = backend.render(0)
            (result['depth']-1.2).square().mean().backward()
            grad = backend.gaussians.get_xyz.grad.norm(dim=-1)
            self.assertGreater(float(grad[backend.gaussians.dygs].sum()),0.)
            self.assertGreater(float(grad[~backend.gaussians.dygs].sum()),0.)

    def test_final_artifacts_use_reference_and_normalized_depth_separately(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=1, pcd_downsample_init=1),
                                   'cuda',directory,nframes=30,
                                   flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            depth = torch.ones(16,16,device='cuda')
            backend.step(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,depth*.1)
            result = backend.evaluate('before_refine')
            self.assertIn('depth_l1_raw',result['mean'])
            self.assertIn('depth_l1_expected',result['mean'])
            self.assertTrue((backend.output/'before_refine/000000_joint.png').is_file())

    def test_shared_map_trains_static_dynamic_geometry_and_keeps_pose_frozen(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=2, iterations=2,
                                        pcd_downsample_init=1, pcd_downsample=1,
                                        save_images=False), 'cuda', directory, nframes=30,
                                   flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            view = camera()
            rgb = torch.ones(3,16,16,device='cuda')*.5
            depth = torch.ones(16,16,device='cuda')
            u = torch.ones(16,16,device='cuda')*.1
            u[:,8:] = .9
            first = backend.step(0, view, rgb, depth, u)
            self.assertGreater(first['static_count'], 0)
            self.assertGreater(first['dynamic_count'], 0)
            self.assertTrue(backend.gaussians.get_xyz.requires_grad)
            self.assertEqual(backend.gaussians.get_features.shape[-1], 3)
            self.assertEqual(backend.gaussians.kf_list, [0])
            self.assertIsNone(view.cam_rot_delta.grad)
            # Change the RGB-D target: shared static geometry participates too.
            second = backend.step(1, view, rgb*.8, depth, u)
            self.assertEqual(second['iterations'], 2)
            self.assertEqual(len(backend.gaussians._delta_xyz), 2)
            self.assertTrue(np.all(backend.viewpoints[1].depth == 1.))
            for offset in backend.gaussians._delta_xyz:
                self.assertEqual(len(offset), int(backend.gaussians.dygs.sum()))
            backend.save()
            self.assertTrue((backend.output/'flow4d_map.pt').is_file())

    def test_pose_window_opt_in_updates_render_pose_and_optimizer_groups(self):
        from pathlib import Path
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=2, iterations=2, pose_window=3,
                                        pcd_downsample_init=1, pcd_downsample=1,
                                        save_images=False), 'cuda', Path(directory), nframes=30,
                                   flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            depth = torch.ones(16,16,device='cuda')
            uncertainty = torch.ones(16,16,device='cuda')*.1
            rgb = torch.ones(3,16,16,device='cuda')*.5
            first = camera()
            backend.step(0, first, rgb, depth, uncertainty)
            second = camera()
            with torch.no_grad():
                second.T[0] = .2
                w2c = torch.eye(4,device='cuda')
                w2c[:3,:3], w2c[:3,3] = second.R, second.T
                second.world_view_transform = w2c.T.contiguous()
                second.full_proj_transform = second.world_view_transform @ second.projection_matrix
                second.camera_center = torch.linalg.inv(second.world_view_transform)[3,:3]
            original_translation = second.T.detach().clone()
            backend.step(1, second, rgb*.8, depth, uncertainty)
            optimized = backend.viewpoints[1]
            self.assertTrue(optimized.cam_rot_delta.requires_grad)
            self.assertTrue(optimized.cam_trans_delta.requires_grad)
            self.assertEqual({round(group['lr'],3) for group in backend.keyframe_optimizers.param_groups},
                             {0.001,0.003,0.01})
            self.assertGreater(float((optimized.T-original_translation).abs().max()),1e-7)
            torch.testing.assert_close(optimized.w2c[:3,:3], optimized.R)
            torch.testing.assert_close(optimized.w2c[:3,3], optimized.T)

    def test_source_pose_revision_preserves_active_map_correction(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend = Flow4DBackend(dict(init_iterations=1, iterations=1,
                                         pcd_downsample_init=1, save_images=False),
                                    'cuda', directory, nframes=30,
                                    flow_estimator=lambda a,b: torch.zeros_like(a[:2]))
            depth = torch.ones(16,16,device='cuda')
            rgb = torch.ones(3,16,16,device='cuda')*.5
            uncertainty = torch.ones(16,16,device='cuda')*.1
            backend.step(0, camera(), rgb, depth, uncertainty)
            view = backend.viewpoints[0]
            source = view.source_w2c.clone()
            active = source.clone()
            active[0,3] += .1
            backend.revise_pose(0, active)
            revised_source = source.clone()
            revised_source[1,3] += .2
            backend.revise_source_pose(0, revised_source)
            expected = active @ torch.linalg.inv(source) @ revised_source
            torch.testing.assert_close(view.w2c, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(view.source_w2c, revised_source, atol=1e-5, rtol=0)
