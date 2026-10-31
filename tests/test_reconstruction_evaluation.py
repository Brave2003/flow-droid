import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch


class CoverageEvaluationTests(unittest.TestCase):
    def test_coverage_excludes_invalid_depth_and_uses_valid_pixel_denominator(self):
        from src.flow_droid.evaluation.reconstruction import depth_coverage
        depth = torch.tensor([[1., 2., 0., float('nan')], [.01, float('inf'), 3., 4.]])
        opacity = torch.tensor([[0., .5, 1., 1.], [1., 1., .75, .25]])
        count, mean, fraction = depth_coverage(depth, opacity)
        self.assertEqual(count, 5)
        self.assertAlmostEqual(mean, .5)
        self.assertAlmostEqual(fraction, .6)

    def test_coverage_with_no_valid_depth_is_explicitly_missing(self):
        from src.flow_droid.evaluation.reconstruction import depth_coverage
        depth = torch.tensor([[0., .01, float('nan'), float('inf')]])
        opacity = torch.tensor([[.1, .2, .3, .4]])
        count, mean, fraction = depth_coverage(depth, opacity)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(mean, .2)
        self.assertEqual(fraction, 0.)


class TemporalEvaluationTests(unittest.TestCase):
    def test_common_validation_frames_reject_training_overlap_and_missing_poses(self):
        from src.flow_droid.evaluation.reconstruction import validation_frames
        self.assertEqual(validation_frames(6,[0,3],range(6),[1,4]),[1,4])
        for ids,poses in [([0,4],range(6)),([1,1],range(6)),([1,6],range(7)),
                          ([1,4],[0,1,2,3,5])]:
            with self.assertRaises(ValueError):
                validation_frames(6,[0,3],poses,ids)
        self.assertEqual(validation_frames(6,[0,3],range(6)),[1,2,4,5])
        with self.assertRaises(ValueError):
            validation_frames(6,[0,3],[0,1,1,2,3,4,5],[1,4])

    def test_refined_checkpoint_cannot_be_relabelled_by_a_mode_override(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'refined.pt'
            torch.save({'schema':'flow4d-reference.v1','options':{'persistent_exposure':True,'refine_exposure':True},
                        'nframes':30,'refinement_completed':True},path)
            with self.assertRaisesRegex(ValueError,'image model'):
                load_map(path,Path(directory)/'output','cpu',trainable=True,overrides={'refine_exposure':False})

    def test_checkpoint_without_explicit_photometric_stage_is_rejected(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'old.pt'
            torch.save({'schema':'flow4d-reference.v1','options':{},'nframes':30},path)
            with self.assertRaisesRegex(ValueError,'photometric stage'):
                load_map(path,Path(directory)/'output','cpu')

    def test_interpolation_brackets_and_holds_outside_trained_time_range(self):
        from src.flow_droid.evaluation.reconstruction import temporal_weights
        self.assertEqual(temporal_weights(5,[0,10,20]),(0,1,.5))
        self.assertEqual(temporal_weights(10,[0,10,20]),(1,1,0.))
        self.assertEqual(temporal_weights(23,[0,10,20]),(2,2,0.))
        with self.assertRaises(ValueError):
            temporal_weights(5,[0,0,20])


@unittest.skipUnless(torch.cuda.is_available(),'CUDA saved-map rendering required')
class CheckpointEvaluationTests(unittest.TestCase):
    def test_checkpoint_roundtrip_preserves_render_background(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);flow=lambda a,b:torch.zeros_like(a[:2])
            model=Flow4DBackend(dict(init_iterations=1,iterations=1,sampling_seed=43),
                                'cuda',root/'source',nframes=30,flow_estimator=flow)
            depth=torch.ones(16,16,device='cuda')
            model.step(0,camera(),torch.ones(3,16,16,device='cuda')*.4,depth,depth*.1)
            model.background=torch.ones(3,device='cuda');model.save()
            restored=load_map(root/'source/flow4d_map.pt',root/'restored','cuda')
            torch.testing.assert_close(restored.background,model.background)
            torch.testing.assert_close(restored.render(0)['render'],model.render(0)['render'])

    def test_saved_map_restores_render_optimizer_binding_and_refuses_online_resume(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            zero_flow=lambda a,b:torch.zeros_like(a[:2])
            original=Flow4DBackend(dict(init_iterations=2,iterations=2,persistent_exposure=True,
                                       sampling_seed=43,pcd_downsample_init=4),'cuda',root/'source',
                                  nframes=30,flow_estimator=zero_flow)
            depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
            for frame,value in [(0,.4),(1,.6)]:
                original.step(frame,camera(),torch.ones(3,16,16,device='cuda')*value,depth,u)
            original.save()
            expected=original.render(1)['render'].detach()
            restored=load_map(root/'source/flow4d_map.pt',root/'restored','cuda',trainable=True,
                              flow_estimator=zero_flow)
            torch.testing.assert_close(restored.render(1)['render'],expected,atol=1e-6,rtol=1e-6)
            groups=restored.gaussians.optimizer.param_groups
            self.assertEqual([g['name'] for g in groups],[g['name'] for g in original.gaussians.optimizer.param_groups])
            for source,target in zip(original.gaussians.optimizer.param_groups,groups):
                for p,q in zip(source['params'],target['params']):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
                    for key,value in original.gaussians.optimizer.state.get(p,{}).items():
                        torch.testing.assert_close(restored.gaussians.optimizer.state[q][key],value,rtol=0,atol=0)
            with self.assertRaises(RuntimeError):
                restored.step(2,camera(),torch.ones(3,16,16,device='cuda'),depth,u)


if __name__=='__main__':
    unittest.main()
