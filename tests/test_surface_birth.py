"""Surface-birth geometry, source-compatibility and debug-export regressions."""
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch


def plane_camera(depth=None, rotation=None):
    return SimpleNamespace(R=torch.eye(3) if rotation is None else rotation,T=torch.zeros(3),
        fx=20.,fy=20.,cx=4.,cy=4.,image_width=9,image_height=9,
        depth=(torch.ones(9,9)*2 if depth is None else depth),
        motion_mask=torch.ones(9,9,dtype=torch.bool))


class SurfaceBirthTests(unittest.TestCase):
    def parameters(self, points, camera, dynamic=None):
        from src.flow_droid.mapping.map_geometry import surface_birth_parameters
        scales=torch.full((len(points),3),math.log(.02))
        rotations=torch.zeros(len(points),4);rotations[:,0]=1
        dynamic=torch.zeros(len(points),dtype=torch.bool) if dynamic is None else dynamic
        updated=surface_birth_parameters(points,scales,rotations,dynamic,camera)
        return scales,rotations,updated

    def test_static_plane_has_normal_thickness_and_dynamic_rows_are_unchanged(self):
        points=torch.tensor([[0.,0.,2.],[.1,0.,2.]])
        scales,rotations,(new_scales,new_rotations,applied)=self.parameters(
            points,plane_camera(),torch.tensor([False,True]))
        self.assertEqual(applied.tolist(),[True,False])
        torch.testing.assert_close(new_scales[0,:2],scales[0,:2])
        self.assertAlmostEqual(float(new_scales[0,2].exp()),.005,places=6)
        torch.testing.assert_close(new_scales[1],scales[1])
        torch.testing.assert_close(new_rotations,rotations)
        torch.testing.assert_close(scales,torch.full_like(scales,math.log(.02)))

    def test_oblique_normal_aligns_local_z_in_world_coordinates(self):
        x=(torch.arange(9)-4)/20
        depth=(2/(1+.4*x))[None].expand(9,-1).clone()
        _,_,(_,q,applied)=self.parameters(torch.tensor([[0.,0.,2.]]),plane_camera(depth))
        self.assertTrue(bool(applied[0]))
        w,x,y,z=q[0]
        normal=torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)))
        expected=torch.tensor([.4,0.,1.]);expected/=expected.norm()
        torch.testing.assert_close(normal,expected,atol=1e-5,rtol=1e-5)
        flipped=torch.diag(torch.tensor([1.,-1.,-1.]))
        _,_,(_,q,applied)=self.parameters(torch.tensor([[0.,0.,-2.]]),plane_camera(rotation=flipped))
        self.assertTrue(bool(applied[0]));torch.testing.assert_close(q[0],torch.tensor([0.,1.,0.,0.]))

    def test_holes_edges_unknown_motion_and_unmeasured_births_keep_legacy_shape(self):
        for value in [0.,float('nan')]:
            camera=plane_camera();camera.depth[4,4]=value
            scales,rotations,(s,q,applied)=self.parameters(torch.tensor([[0.,0.,2.]]),camera)
            self.assertFalse(bool(applied.any()))
            torch.testing.assert_close(s,scales);torch.testing.assert_close(q,rotations)
        camera=plane_camera();camera.depth[4,5]=3.
        self.assertFalse(bool(self.parameters(torch.tensor([[0.,0.,2.]]),camera)[2][2].any()))
        camera=plane_camera();camera.motion_mask[4,4]=False
        self.assertFalse(bool(self.parameters(torch.tensor([[0.,0.,2.]]),camera)[2][2].any()))
        self.assertFalse(bool(self.parameters(torch.tensor([[0.,0.,3.]]),plane_camera())[2][2].any()))
        self.assertFalse(bool(self.parameters(torch.tensor([[100.,0.,2.]]),plane_camera())[2][2].any()))

    def test_empty_and_small_births_remain_finite(self):
        for count in [0,1,3]:
            points=torch.tensor([[0.,0.,2.]]).repeat(count,1)
            _,_,(scales,rotations,applied)=self.parameters(points,plane_camera())
            self.assertEqual(len(applied),count)
            self.assertTrue(bool(scales.isfinite().all()));self.assertTrue(bool(rotations.isfinite().all()))

    def test_motion_boundary_and_tiny_legacy_scales_fall_back(self):
        from src.flow_droid.mapping.map_geometry import surface_birth_parameters
        camera=plane_camera();camera.motion_mask[4,5]=False
        self.assertFalse(bool(self.parameters(torch.tensor([[0.,0.,2.]]),camera)[2][2].any()))
        points=torch.tensor([[0.,0.,2.]])
        scales=torch.full((1,3),math.log(1e-5));q=torch.tensor([[1.,0.,0.,0.]])
        new_scales,new_q,applied=surface_birth_parameters(
            points,scales,q,torch.zeros(1,dtype=torch.bool),plane_camera())
        self.assertFalse(bool(applied.any()))
        torch.testing.assert_close(new_scales,scales);torch.testing.assert_close(new_q,q)

    def test_existing_anisotropic_shapes_are_not_reoriented(self):
        from src.flow_droid.mapping.map_geometry import surface_birth_parameters
        points=torch.tensor([[0.,0.,2.]])
        scales=torch.tensor([[.02,.03,.01]]).log()
        q=torch.tensor([[1.,0.,0.,0.]])
        new_scales,new_q,applied=surface_birth_parameters(
            points,scales,q,torch.zeros(1,dtype=torch.bool),plane_camera())
        self.assertFalse(bool(applied.any()))
        torch.testing.assert_close(new_scales,scales);torch.testing.assert_close(new_q,q)

    def test_invalid_ratio_and_checkpoint_relabelling_are_rejected_before_cuda(self):
        from src.flow_droid.mapping.map_geometry import validate_surface_thickness
        from src.flow_droid.mapping.checkpoint import load_map
        for ratio in [0.,.01,1.1,float('nan')]:
            with self.assertRaises(ValueError):validate_surface_thickness(ratio)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'reference.pt'
            torch.save(dict(schema='flow4d-reference.v1',options={},nframes=30,
                            refinement_completed=False),path)
            with self.assertRaisesRegex(ValueError,'birth geometry'):
                load_map(path,root/'output','cpu',overrides={'surface_birth':True})


@unittest.skipUnless(torch.cuda.is_available(),'CUDA birth/render lifecycle required')
class SurfaceBirthIntegrationTests(unittest.TestCase):
    def test_debug_exports_preserve_mask_loss_and_parameter_updates(self):
        from unittest.mock import patch
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);flow=lambda a,b:torch.zeros_like(a[:2])
            original=Flow4DBackend(dict(init_iterations=2,iterations=4,sampling_seed=43,
                pcd_downsample_init=4,flow_loss=0,mask_loss=.1,memory_efficient=True),
                'cuda',root/'original',nframes=30,flow_estimator=flow)
            depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
            for frame in [0,1]:
                original.step(frame,camera(),torch.ones(3,16,16,device='cuda')*.4,depth,u)
            original.save()
            results=[]
            for debug in [False,True]:
                model=load_map(root/'original/flow4d_map.pt',root/str(debug),'cuda',trainable=True,
                               flow_estimator=flow)
                exposure=[p for frame,view in model.viewpoints.items() if frame!=0
                          for p in (view.exposure_a,view.exposure_b)]
                model.keyframe_optimizers=torch.optim.Adam(exposure,lr=.01)
                model.keyframe_scheduler=torch.optim.lr_scheduler.ConstantLR(model.keyframe_optimizers,factor=1.)
                model.save_results=debug
                torch.manual_seed(43)
                with patch('src.flow_droid.mapping.reference.mapping.plt.savefig') as savefig:
                    model.map([1,0],iters=4,dynamic_network='offset')
                    self.assertEqual(savefig.call_count,2 if debug else 0)
                self.assertEqual((model.output/'mapping').exists(),debug)
                results.append((model.last_loss,[p.detach().clone() for group in
                    model.gaussians.optimizer.param_groups for p in group['params']]))
            self.assertAlmostEqual(results[0][0],results[1][0],places=6)
            self.assertEqual(len(results[0][1]),len(results[1][1]))
            for first,second in zip(results[0][1],results[1][1]):
                torch.testing.assert_close(first,second,atol=1e-6,rtol=1e-6)

    def test_static_birth_roundtrip_preserves_dynamic_gmm_and_offset_rows(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        states=[]
        with tempfile.TemporaryDirectory() as directory:
            for enabled in [False,True]:
                torch.manual_seed(43);torch.cuda.manual_seed_all(43)
                output=Path(directory)/str(enabled)
                backend=Flow4DBackend(dict(init_iterations=1,iterations=1,sampling_seed=43,
                    surface_birth=enabled,isotropic_weight=1,pcd_downsample_init=4),
                    'cuda',output,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
                depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
                view=backend._camera(0,camera(),torch.ones(3,16,16,device='cuda')*.4,depth,u)
                backend._new_node(view);backend.viewpoints[0]=view;backend._insert(view,True)
                gs=backend.gaussians
                states.append({key:getattr(gs,key).detach().clone() for key in
                    ('_xyz','_scaling','_rotation','dygs','_rot_quat')})
                self.assertEqual(len(gs._delta_xyz[0]),int(gs.dygs.sum()))
                backend.save()
                restored=load_map(output/'flow4d_map.pt',output/'restored','cuda')
                torch.testing.assert_close(restored.render(0)['render'],backend.render(0)['render'],atol=1e-6,rtol=0)
            torch.testing.assert_close(states[0]['_xyz'],states[1]['_xyz'],atol=0,rtol=0)
            torch.testing.assert_close(states[0]['dygs'],states[1]['dygs'])
            dynamic=states[0]['dygs']
            for field in ['_scaling','_rotation']:
                torch.testing.assert_close(states[0][field][dynamic],states[1][field][dynamic],atol=0,rtol=0)
            torch.testing.assert_close(states[0]['_rot_quat'],states[1]['_rot_quat'],atol=0,rtol=0)
            self.assertTrue(bool((states[1]['_scaling'][~dynamic,2]<states[0]['_scaling'][~dynamic,2]).any()))


if __name__=='__main__':unittest.main()
