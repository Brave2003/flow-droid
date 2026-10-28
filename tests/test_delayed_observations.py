from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json
from pathlib import Path
import tempfile

import torch


class DelayedSnapshotTests(unittest.TestCase):
    def test_input_failure_is_journaled_before_camera_construction(self):
        from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
        from src.flow_droid.observability.mapping import MappingObservationJournal
        class MissingInput:
            def __getitem__(self,frame):raise OSError('injected missing RGB-D')
        mapper=Flow4DMapper.__new__(Flow4DMapper);mapper.reader=MissingInput()
        with tempfile.TemporaryDirectory() as directory:
            mapper.observation_journal=MappingObservationJournal(directory)
            with self.assertRaisesRegex(OSError,'missing RGB-D'):
                mapper._map_node(4,torch.eye(4),torch.ones(2,2),SimpleNamespace(available_frame=9),kind='keyframe')
            mapper.observation_journal.close()
            rows=[json.loads(line) for line in (Path(directory)/'observations.jsonl').read_text().splitlines()]
        self.assertEqual([row['status'] for row in rows],['started','failed'])
        self.assertTrue(all(row['frame_id']==4 for row in rows))

    def test_tracker_publishes_completed_writes_only_for_extra_observation_mode(self):
        from src.tracker import Tracker
        calls=[];tracker=Tracker.__new__(Tracker)
        tracker.cfg={'mapping':{'backend':'flow4d','flow4d':{'observation_stride':3}}}
        tracker.device='cuda:0';tracker.pipe=SimpleNamespace(send=lambda value:calls.append('send'))
        with patch('torch.cuda.synchronize',side_effect=lambda device:calls.append('synchronize')):
            tracker._send_mapping({'end':False})
            self.assertEqual(calls,['synchronize','send'])
            calls.clear();tracker.cfg['mapping']['flow4d']['observation_stride']=0
            tracker._send_mapping({'end':False})
            self.assertEqual(calls,['send'])

    def test_snapshot_owns_rows_affine_and_rejects_future_reference(self):
        from src.flow_droid.mapping.delayed import capture_snapshot
        video=SimpleNamespace(counter=SimpleNamespace(value=3),device='cpu',cfg={'device':'cpu'},
                              timestamp=torch.tensor([0.,9.,18.,0.]),
                              poses=torch.arange(28.).reshape(4,7),
                              uncertainties=torch.ones(4,2,2),affine_weights=torch.ones(4),
                              get_lock=nullcontext)
        snap=capture_snapshot(video,[0,1],18,'cpu')
        self.assertEqual(snap.video.counter.value,2)
        snap.video.poses.zero_();snap.video.affine_weights.zero_();snap.poses.zero_()
        self.assertGreater(float(video.poses.sum()),0.)
        torch.testing.assert_close(video.affine_weights,torch.ones(4))
        self.assertEqual(video.counter.value,3)
        with self.assertRaises(ValueError):capture_snapshot(video,[1,2],9,'cpu')
        shifted=capture_snapshot(video,[1,2],18,'cpu')
        self.assertEqual(shifted.video.timestamp[:2].tolist(),[9.,18.])
        torch.testing.assert_close(shifted.poses[1],video.poses[1])
        self.assertNotIn('tracking',video.cfg)

    def test_ready_queue_handles_short_warmup_backlog_and_end(self):
        from src.flow_droid.mapping.delayed import ready_keyframes
        pending=[8,9,10,11,12]
        ready,pending,initialized=ready_keyframes(pending,7,False,False)
        self.assertEqual(ready,list(range(8)));self.assertTrue(initialized)
        ready,pending,initialized=ready_keyframes(pending+[13],7,initialized,False)
        self.assertEqual(ready,[8]);self.assertEqual(pending,[9,10,11,12,13])
        ready,pending,initialized=ready_keyframes(pending,7,initialized,True)
        self.assertEqual(ready,[9,10,11,12,13]);self.assertEqual(pending,[])
        ready,_,_=ready_keyframes([],3,False,True)
        self.assertEqual(ready,[0,1,2,3])


@unittest.skipUnless(torch.cuda.is_available(),'CUDA private native DROID solve required')
class DelayedSolverTests(unittest.TestCase):
    def test_native_intermediate_solve_preserves_every_shared_tensor(self):
        from src import config
        from src.depth_video import DepthVideo
        from src.modules.droid_net import DroidNet
        from src.trajectory_filler import PoseTrajectoryFiller
        from src.flow_droid.mapping.delayed import capture_snapshot,revised_observation_pose
        cfg=config.load_config('configs/flow_droid/joint_quality.yaml')
        cfg['cam']['H_out']=cfg['cam']['W_out']=128
        cfg['tracking']['buffer']=4;cfg['device']='cuda:0'
        printer=SimpleNamespace(print=lambda *args:None)
        video=DepthVideo(cfg,printer);video.counter.value=2
        video.timestamp[:2]=torch.tensor([0.,9.],device='cuda')
        video.intrinsics[:]=torch.tensor([10.,10.,8.,8.],device='cuda')
        video.uncertainties[:]=.1
        net=DroidNet().cuda().eval()
        weights=torch.load('pretrained/droid.pth',map_location='cpu',weights_only=True)
        weights={k.replace('module.',''):v for k,v in weights.items()}
        for k in ('update.weight.2.weight','update.weight.2.bias','update.delta.2.weight','update.delta.2.bias'):
            weights[k]=weights[k][:2]
        net.load_state_dict(weights)
        image=torch.rand(1,3,128,128,device='cuda')
        normalized=(image[None]-image.new_tensor([.485,.456,.406])[None,None,:,None,None])
        normalized/=image.new_tensor([.229,.224,.225])[None,None,:,None,None]
        with torch.no_grad(),torch.amp.autocast('cuda'):
            feature=net.fnet(normalized);context,inp=net.cnet(normalized).split(128,dim=2)
        video.fmaps[:2]=feature[0];video.nets[:2]=context[0,0].tanh();video.inps[:2]=inp[0,0].relu()
        before={k:v.clone() for k,v in vars(video).items() if torch.is_tensor(v)}
        shared=PoseTrajectoryFiller(cfg,net,video,printer,device='cuda:0')
        with self.assertRaisesRegex(ValueError,'owned'):
            shared.estimate_intermediate(4,image,torch.tensor([80,80,64,64.]))
        snapshot=capture_snapshot(video,[0,1],9,'cuda:0')
        filler=PoseTrajectoryFiller(cfg,net,snapshot.video,printer,device='cuda:0')
        pose,refs=filler.estimate_intermediate(4,image,torch.tensor([80,80,64,64.]))
        self.assertEqual(refs,[0,9]);self.assertTrue(bool(pose.isfinite().all()))
        self.assertEqual(video.counter.value,2);self.assertEqual(snapshot.video.counter.value,2)
        for k,v in before.items():torch.testing.assert_close(getattr(video,k),v,atol=0,rtol=0)
        origin=video.poses[0].clone();moved=origin.clone();moved[0]=-2
        base=torch.eye(4,device='cuda');base[0,3]=.3
        corrected=revised_observation_pose(base,origin,origin,moved,moved,.4)
        self.assertAlmostEqual(float(corrected[0,3]),2.3,places=5)
        rotated=origin.clone();rotated[5:7]=2**-.5
        base[0,3]=1.
        corrected=revised_observation_pose(base,origin,origin,origin,rotated,.5)
        torch.testing.assert_close(corrected[:2,3],base.new_tensor([2**-.5,-2**-.5]),atol=1e-5,rtol=0)


if __name__=='__main__':unittest.main()
