import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class PhotometricTests(unittest.TestCase):
    def test_online_structural_loss_respects_static_mask_and_keeps_depth_gradient(self):
        from src.flow_droid.mapping.reference.mapping_loss import get_loss_mapping
        rgb=torch.full((3,16,16),.5)
        view=SimpleNamespace(original_image=rgb,depth=np.ones((16,16),np.float32),
                             motion_mask=torch.arange(16)[:,None].expand(16,16)<8,
                             exposure_a=torch.tensor(0.),exposure_b=torch.tensor(0.))
        config={'Training':{'monocular':False,'alpha':.9,'rgb_boundary_threshold':.01,
                            'online_dssim_weight':.2}}
        image=torch.full_like(rgb,.3,requires_grad=True)
        depth=torch.full((1,16,16),.8,requires_grad=True)
        loss=get_loss_mapping(config,image,depth,view,torch.ones_like(depth),rm_dynamic=True)
        loss.backward();gradient=depth.grad.clone()
        self.assertGreater(float(image.grad[:,:8].abs().sum()),0.)
        self.assertEqual(float(image.grad[:,8:].abs().sum()),0.)
        config['Training']['online_dssim_weight']=0.
        image2=image.detach().clone().requires_grad_();depth2=depth.detach().clone().requires_grad_()
        plain=get_loss_mapping(config,image2,depth2,view,torch.ones_like(depth2),rm_dynamic=True)
        plain.backward()
        self.assertGreater(float(loss),float(plain))
        torch.testing.assert_close(depth2.grad,gradient)

    def test_expected_depth_supervision_separates_geometry_from_opacity(self):
        from src.flow_droid.mapping.reference.mapping_loss import geometry_depth
        z=torch.tensor([3.],requires_grad=True)
        opacity=torch.tensor([.25],requires_grad=True)
        accumulated=z*opacity
        prediction=geometry_depth({'Training':{'geometry_depth':'expected'}},accumulated,opacity)
        (prediction-2).abs().sum().backward()
        torch.testing.assert_close(prediction,torch.tensor([3.]))
        torch.testing.assert_close(z.grad,torch.tensor([1.]))
        torch.testing.assert_close(opacity.grad,torch.tensor([0.]))
        torch.testing.assert_close(geometry_depth({'Training':{}},accumulated,opacity),accumulated)

    def test_observed_image_uses_the_trained_stage_model_not_stale_exposures(self):
        from src.flow_droid.mapping.photometric import observed_image
        camera = SimpleNamespace(exposure_a=torch.tensor(np.log(2.)),exposure_b=torch.tensor(.1))
        image = torch.ones(3,2,2)*.2
        torch.testing.assert_close(observed_image(image,camera,refined=False,refine_exposure=False),image*2+.1)
        torch.testing.assert_close(observed_image(image,camera,refined=True,refine_exposure=False),image)
        torch.testing.assert_close(observed_image(image,camera,refined=True,refine_exposure=True),image*2+.1)

    def test_persistent_exposure_keeps_anchor_and_optimizer_moments(self):
        from src.flow_droid.mapping.photometric import ExposureOptimizer
        first = SimpleNamespace(exposure_a=torch.nn.Parameter(torch.tensor(0.)),
                                exposure_b=torch.nn.Parameter(torch.tensor(0.)))
        later = SimpleNamespace(exposure_a=torch.nn.Parameter(torch.tensor(0.)),
                                exposure_b=torch.nn.Parameter(torch.tensor(0.)))
        state = ExposureOptimizer()
        state.add(0,first)
        state.add(1,later)
        (later.exposure_a-1).square().backward()
        state.optimizer.step()
        parameter = later.exposure_a
        previous = state.optimizer.state[parameter]['exp_avg'].clone()
        state.add(1,later)
        state.add(2,SimpleNamespace(exposure_a=torch.nn.Parameter(torch.tensor(0.)),
                                  exposure_b=torch.nn.Parameter(torch.tensor(0.))))
        torch.testing.assert_close(state.optimizer.state[parameter]['exp_avg'],previous)
        self.assertEqual(len(state.frames),3)
        self.assertFalse(first.exposure_a.requires_grad)
        self.assertEqual(float(first.exposure_a),0.)
        state.optimizer.zero_grad(set_to_none=True)
        self.assertIsNone(later.exposure_a.grad)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA RGB-D sampling required')
class MappingQualityTests(unittest.TestCase):
    def test_expected_depth_has_correct_opacity_gradient_through_real_rasterizer(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.reference.renderer import render
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=1,iterations=1),'cuda',directory,nframes=30,
                                  flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            gs=backend.gaussians
            gs._xyz=torch.nn.Parameter(torch.tensor([[0.,0.,2.]],device='cuda'))
            gs._scaling=torch.nn.Parameter(torch.full((1,3),float(np.log(.2)),device='cuda'))
            gs._rotation=torch.nn.Parameter(torch.tensor([[1.,0.,0.,0.]],device='cuda'))
            gs._opacity=torch.nn.Parameter(torch.zeros(1,1,device='cuda'))
            gs._features_dc=torch.nn.Parameter(torch.zeros(1,1,3,device='cuda'))
            gs._features_rest=torch.nn.Parameter(torch.empty(1,0,3,device='cuda'))
            gs.dygs=torch.zeros(1,dtype=torch.bool,device='cuda')
            depth=torch.ones(16,16,device='cuda')*2
            view=backend._camera(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,depth*.1)
            package=render(view,gs,backend.pipeline_params,backend.background,
                           differentiable_opacity=True)
            prediction=package['depth'][0,8,8]/package['opacity'][0,8,8]
            (prediction-3).square().backward()
            self.assertAlmostEqual(float(prediction),2.,places=5)
            self.assertLess(float(gs._opacity.grad.abs().max()),1e-4)
            self.assertAlmostEqual(float(gs._xyz.grad[0,2]),-2.,places=3)

    def test_sampling_seed_repeats_actual_rgbd_birth_samples(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with ExitStack() as stack:
            backends=[]
            for _ in range(2):
                directory=stack.enter_context(tempfile.TemporaryDirectory())
                backend=Flow4DBackend(dict(init_iterations=1,iterations=1,sampling_seed=43,
                                          pcd_downsample_init=4),'cuda',directory,nframes=30,
                                          flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
                backends.append(backend)
            samples=[]
            for backend in backends:
                depth=torch.ones(16,16,device='cuda')
                view=backend._camera(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,depth*.1)
                view.original_image=view.original_image.to('cuda')
                values=backend.gaussians.create_pcd_from_image(view,init=True,depthmap=view.depth)
                stratified=backend.gaussians.create_pcd_from_image(view,init=True,depthmap=view.depth,
                                                                  new_mask=torch.ones(16,16,dtype=torch.bool))
                samples.append((values[0].detach().cpu(),stratified[0].detach().cpu()))
            for branch in range(2):
                self.assertGreater(len(samples[0][branch]),4)
                torch.testing.assert_close(samples[0][branch],samples[1][branch],rtol=0,atol=0)

    def test_backend_persistent_exposure_clears_stale_gradients_and_trains_refinement(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=4,persistent_exposure=True,
                                      refine_exposure=True,refine_iterations=2,sampling_seed=43,
                                      pcd_downsample_init=4,save_images=False),'cuda',directory,nframes=30,
                                      flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            depth=torch.ones(16,16,device='cuda')
            for frame,value in [(0,.4),(1,.6)]:
                backend.step(frame,camera(),torch.ones(3,16,16,device='cuda')*value,depth,depth*.1)
            optimizer=backend.keyframe_optimizers
            parameter=backend.viewpoints[1].exposure_a
            previous_step=float(optimizer.state[parameter]['step'])
            parameter.grad=torch.ones_like(parameter)*10000
            backend.step(2,camera(),torch.ones(3,16,16,device='cuda')*.7,depth,depth*.1)
            self.assertIs(backend.keyframe_optimizers,optimizer)
            self.assertGreater(float(optimizer.state[parameter]['step']),previous_step)
            self.assertLess(float(optimizer.state[parameter]['exp_avg'].abs().max()),1.)
            previous_step=float(optimizer.state[parameter]['step'])
            backend.color_refinement(dynamic_network='offset')
            self.assertEqual(float(optimizer.state[parameter]['step']),previous_step+2)
            self.assertTrue(backend.refinement_completed)
            self.assertFalse(backend.viewpoints[0].exposure_a.requires_grad)
            self.assertEqual(float(backend.viewpoints[0].exposure_a),0.)


if __name__=='__main__':
    unittest.main()
