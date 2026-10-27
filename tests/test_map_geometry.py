import unittest
from types import SimpleNamespace
import torch


def camera():
    return SimpleNamespace(R=torch.eye(3),T=torch.zeros(3),fx=20.,fy=20.,cx=4.,cy=4.)


class GeometryTests(unittest.TestCase):
    def test_historical_plane_loss_does_not_optimize_unborn_dynamic_rows(self):
        from src.flow_droid.mapping.map_geometry import SparseGeometry
        xyz=torch.tensor([[0.,0.,1.95],[.05,0.,1.95]])
        offsets=torch.zeros(2,3,requires_grad=True)
        gs=SimpleNamespace(get_xyz=xyz,_xyz=xyz,dygs=torch.ones(2,dtype=torch.bool),unique_kfIDs=torch.tensor([0,10]))
        backend=SimpleNamespace(gaussians=gs,options={'plane_weight':.1},device='cpu')
        view=camera();view.uid=0;view.depth=(torch.ones(8,8)*2).numpy()
        SparseGeometry(backend).loss(view,offsets).backward()
        self.assertLess(float(offsets.grad[0,2]),0.)
        self.assertEqual(float(offsets.grad[1].abs().sum()),0.)

    def test_historical_rigidity_ignores_edges_with_unborn_endpoints(self):
        from src.flow_droid.mapping.map_geometry import SparseGeometry
        xyz=torch.tensor([[0.,0.,2.],[.05,0.,2.]])
        gs=SimpleNamespace(get_xyz=xyz,_xyz=xyz,dygs=torch.ones(2,dtype=torch.bool),
                           unique_kfIDs=torch.tensor([0,10]),_features_dc=torch.zeros(2,1,3),
                           get_delta_xyz=lambda i:torch.zeros(2,3))
        backend=SimpleNamespace(gaussians=gs,options={'rigidity_weight':1.},device='cpu',
                                viewpoints={10:None},work_stats=None)
        helper=SparseGeometry(backend);helper._graph()
        offsets=torch.tensor([[0.,0.,0.],[.1,0.,0.]],requires_grad=True)
        view=camera();view.uid=0
        loss=helper.loss(view,offsets)
        self.assertEqual(float(loss),0.)
        loss.backward();self.assertEqual(float(offsets.grad.abs().sum()),0.)

    def test_pixel_scales_grow_with_depth_and_sampling_spacing(self):
        from src.flow_droid.mapping.map_geometry import pixel_scales
        z=torch.tensor([1.,2.])
        scale=pixel_scales(z,20.,4).exp()
        torch.testing.assert_close(scale[1],scale[0]*2)
        self.assertTrue(bool(scale.isfinite().all()))

    def test_depth_normals_reject_edges_and_plane_loss_has_correct_gradient(self):
        from src.flow_droid.mapping.map_geometry import depth_surface, plane_loss
        depth=torch.ones(8,8)*2
        points,normals,valid=depth_surface(depth,camera())
        torch.testing.assert_close(normals[3,3],torch.tensor([0.,0.,1.]))
        self.assertFalse(bool(valid[0].any()))
        p=torch.tensor([[0.,0.,1.95]],requires_grad=True)
        loss=plane_loss(p,camera(),depth,points,normals,valid)
        loss.backward()
        self.assertLess(float(p.grad[0,2]),0.)
        depth[:,4:]=4
        _,_,valid=depth_surface(depth,camera())
        self.assertFalse(bool(valid[:,3:5].any()))

    def test_edge_lengths_allow_rotation_and_penalize_stretch(self):
        from src.flow_droid.mapping.map_geometry import edge_length_loss
        base=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        edges=torch.tensor([[0,1],[0,2]])
        rotated=base@torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        self.assertAlmostEqual(float(edge_length_loss(rotated,edges,torch.ones(2))),0.)
        self.assertGreater(float(edge_length_loss(rotated*2,edges,torch.ones(2))),0.)

    def test_birth_filter_requires_coverage_depth_and_color_agreement(self):
        from src.flow_droid.mapping.map_geometry import redundant_pixels
        depth=torch.ones(2,2)*2;alpha=torch.ones(2,2)
        rendered=depth.clone();rendered[0,1]=3
        rgb=torch.ones(3,2,2)*.5;image=rgb.clone();image[:,1,0]=0
        alpha[1,1]=.2
        mask=redundant_pixels(depth,rendered,alpha,rgb,image)
        self.assertEqual(mask.tolist(),[[True,False],[False,False]])


if __name__=='__main__':unittest.main()
