import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


class CausalTrackingTests(unittest.TestCase):
    def test_unfinished_frame_cannot_be_marked_complete(self):
        from src.flow_droid.observability.trajectory import CausalPoseJournal
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'incomplete frame'):
                with CausalPoseJournal(directory, {'device': 'cpu'}) as journal:
                    journal.begin_frame(0)
            metadata = json.loads((Path(directory)/'causal_metadata.json').read_text())
            self.assertEqual(metadata['status'],'failed')

    def test_reference_selection_is_strictly_past_and_rejects_missing_history(self):
        from src.flow_droid.tracking.causal_pose import past_references
        self.assertEqual(past_references(torch.tensor([0., 9., 18.]), 20), (1, 2))
        with self.assertRaises(ValueError):
            past_references(torch.tensor([0., 9., 30.]), 20)
        with self.assertRaises(ValueError):
            past_references(torch.tensor([0.]), 4)

    def test_scratch_slot_restores_all_slot_fields_and_counter_after_failure(self):
        from src.flow_droid.tracking.causal_pose import temporary_video_slot
        video = SimpleNamespace(counter=SimpleNamespace(value=2), poses=torch.arange(28.).reshape(4, 7),
                                features=torch.arange(12.).reshape(4, 3),disps=torch.ones(4,3),get_lock=nullcontext)
        original = {name: value.clone() for name, value in vars(video).items() if torch.is_tensor(value)}
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with temporary_video_slot(video,source_indices=(0,1)):
                video.counter.value += 1
                video.poses[2] = -1
                video.features[2] = -2
                video.disps[0] = -3
                raise RuntimeError('injected')
        self.assertEqual(video.counter.value, 2)
        for name, value in original.items():
            torch.testing.assert_close(getattr(video, name), value)
        video.counter.value = 4
        with self.assertRaises(ValueError):
            with temporary_video_slot(video):
                self.fail('full video must be rejected before mutation')

    def test_journal_records_every_status_and_failure_without_inventing_a_pose(self):
        from src.flow_droid.observability.trajectory import CausalPoseJournal
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                with CausalPoseJournal(directory, {'device': 'cpu'}) as journal:
                    journal.begin_frame(0)
                    journal.record(0, 'warmup', None, [], .01)
                    journal.begin_frame(1)
                    journal.record(1, 'tracked_local', np.eye(4), [0], .02)
                    journal.begin_frame(2)
                    raise RuntimeError('injected')
            rows = [json.loads(line) for line in (Path(directory)/'causal_trajectory.jsonl').read_text().splitlines()]
            self.assertEqual([row['status'] for row in rows], ['warmup','tracked_local','failed'])
            self.assertIsNone(rows[0]['c2w'])
            self.assertIsNone(rows[2]['c2w'])
            metadata = json.loads((Path(directory)/'causal_metadata.json').read_text())
            self.assertEqual(metadata['status'], 'failed')
            self.assertFalse(metadata['ground_truth_used'])
            self.assertEqual(metadata['counts']['failed'], 1)

    def test_journal_rejects_future_references_and_duplicate_frames(self):
        from src.flow_droid.observability.trajectory import CausalPoseJournal
        with tempfile.TemporaryDirectory() as directory:
            with CausalPoseJournal(directory, {'device': 'cpu'}) as journal:
                with self.assertRaises(ValueError):
                    journal.record(3, 'tracked_local', np.eye(4), [4], .01)
                journal.record(3, 'tracked_keyframe', np.eye(4), [], .01)
                with self.assertRaises(ValueError):
                    journal.record(3, 'tracked_keyframe', np.eye(4), [], .01)

    def test_report_evaluates_causal_poses_and_exposes_warmup_coverage(self):
        from src.flow_droid.observability.trajectory import CausalPoseJournal
        from src.flow_droid.evaluation.run_report import evaluate_droid_run
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, :3, 3] = [[0,0,0],[1,0,0],[1,1,0],[1,1,1]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savetxt(root/'gt_poses.txt', [[i,*p[:3,3],0,0,0,1] for i,p in enumerate(poses)])
            with CausalPoseJournal(root, {'device': 'cpu'}) as journal:
                journal.record(0, 'warmup', None, [], .01)
                for i in range(1,4):
                    journal.record(i, 'tracked_local', poses[i], [0], .02)
            result = evaluate_droid_run(root)
        self.assertEqual(result['causal_online']['matched_frame_ids'], [1,2,3])
        self.assertLess(result['causal_online']['ate']['rmse_m'], 1e-12)
        self.assertEqual(result['causal_coverage']['warmup'], 1)
        self.assertEqual(result['causal_coverage']['tracked'], 3)
        self.assertEqual(result['causal_coverage']['total_records'], 4)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA local BA required')
class CausalSolverTests(unittest.TestCase):
    def test_local_ba_uses_measured_reference_depth_and_preserves_persistent_video(self):
        from src import config
        from src.depth_video import DepthVideo
        from src.modules.droid_net import DroidNet
        from src.trajectory_filler import PoseTrajectoryFiller
        from src.factor_graph import FactorGraph
        cfg = config.load_config('configs/flow_droid/flow4d_sensor_causal.yaml')
        cfg['cam']['H_out'] = cfg['cam']['W_out'] = 128
        cfg['tracking']['buffer'] = 4
        video = DepthVideo(cfg,SimpleNamespace(print=lambda *args:None))
        video.counter.value = 2
        video.timestamp[:2] = torch.tensor([0.,1.],device='cuda')
        video.poses[:] = torch.tensor([0,0,0,0,0,0,1.],device='cuda')
        video.intrinsics[:] = torch.tensor([10,10,8,8.],device='cuda')
        video.uncertainties[:] = .1
        video.mono_disps[:2] = 2.
        net = DroidNet().cuda().eval()
        weights = torch.load('pretrained/droid.pth',map_location='cpu',weights_only=True)
        weights = {key.replace('module.',''):value for key,value in weights.items()}
        for key in ('update.weight.2.weight','update.weight.2.bias','update.delta.2.weight','update.delta.2.bias'):
            weights[key] = weights[key][:2]
        net.load_state_dict(weights)
        image = torch.rand(1,3,128,128,device='cuda')
        normalized = (image[None] - image.new_tensor([.485,.456,.406])[None,None,:,None,None])
        normalized = normalized/image.new_tensor([.229,.224,.225])[None,None,:,None,None]
        with torch.no_grad(),torch.amp.autocast('cuda'):
            feature = net.fnet(normalized)[0]
            context,inp = net.cnet(normalized).split(128,dim=2)
        video.fmaps[:2] = feature[None]
        video.nets[:2] = context[0,0].tanh()
        video.inps[:2] = inp[0,0].relu()
        before = {key:value.clone() for key,value in vars(video).items() if torch.is_tensor(value)}
        factors = []
        source_disparities = []
        class SpyGraph(FactorGraph):
            def add_factors(self, ii, jj, *args, **kwargs):
                factors.extend(zip(ii.tolist(),jj.tolist()))
                source_disparities.append(self.video.disps[ii].clone())
                return super().add_factors(ii,jj,*args,**kwargs)
        filler = PoseTrajectoryFiller(cfg,net,video,SimpleNamespace(),device='cuda:0')
        with patch('src.trajectory_filler.FactorGraph',SpyGraph):
            pose,references = filler.estimate_causal(2,image,torch.tensor([80,80,64,64.]),feature)
        self.assertEqual(factors,[(0,2),(1,2)])
        for source in source_disparities:
            torch.testing.assert_close(source,torch.full_like(source,2.))
        self.assertEqual(references,[0,1])
        self.assertTrue(bool(pose.isfinite().all()))
        self.assertEqual(video.counter.value,2)
        for key,value in before.items():
            torch.testing.assert_close(getattr(video,key),value,rtol=0,atol=0,msg=key)


if __name__ == '__main__':
    unittest.main()
