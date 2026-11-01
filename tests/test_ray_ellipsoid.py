import unittest
import torch
from src.flow_droid.mapping.opacity_ray_evidence import ray_ellipsoid_front, confirm_views, reliable_background

class RayEvidenceTests(unittest.TestCase):
    def test_ray_support_and_depth_margin(self):
        rays=torch.tensor([[0.,0.,1.],[2.,0.,1.]])
        means=torch.tensor([0.,0.,2.]);cov=torch.diag(torch.tensor([.01,.01,.01]))
        mask=ray_ellipsoid_front(rays,means,cov,torch.tensor([2.5,9.]),margin=.05,near=.01)
        self.assertEqual(mask.tolist(),[True,False])
        self.assertFalse(bool(ray_ellipsoid_front(rays[:1],means,cov,torch.tensor([2.34]),margin=.05,near=.01)[0]))

    def test_tilted_ellipsoid_edge_can_be_before_center(self):
        # Correlated x/z: at negative x, the near edge is in front of the center.
        cov=torch.tensor([[.16,0.,.14],[0.,.01,0.],[.14,0.,.16]])
        rays=torch.tensor([[-.4,0.,1.]])
        self.assertTrue(bool(ray_ellipsoid_front(rays,torch.tensor([0.,0.,2.]),cov,torch.tensor([1.9]),margin=.05,near=.01)[0]))

    def test_degenerate_covariance_is_unknown_not_exception(self):
        rays=torch.tensor([[0.,0.,1.]])
        self.assertFalse(bool(ray_ellipsoid_front(rays,torch.tensor([0.,0.,2.]),torch.zeros(3,3),torch.tensor([5.]))[0]))

    def test_unknown_mask_and_distinct_view_confirmation(self):
        depth=torch.ones(3,3)*2.;mask=torch.ones(3,3,dtype=torch.bool);mask[0,0]=False
        reliable=reliable_background(depth,mask,near=.01,continuity=.1)
        self.assertFalse(bool(reliable[0,0]));self.assertFalse(bool(reliable[0,1]));self.assertTrue(bool(reliable[2,2]))
        flags={1:torch.tensor([True,False]),2:torch.tensor([True,True])};confirmed=confirm_views(flags)
        self.assertEqual(confirmed.tolist(),[True,False])

if __name__=='__main__':unittest.main()

class PairSelectionTests(unittest.TestCase):
    def test_two_distinct_uids_and_threshold(self):
        from src.flow_droid.mapping.opacity_ray_runtime import select_pairs
        pairs=[{'row':1,'uid':2,'weight':.1},{'row':1,'uid':2,'weight':.2},
               {'row':1,'uid':3,'weight':.2},{'row':2,'uid':2,'weight':.4}]
        self.assertEqual(len(select_pairs({'pairs':pairs},.1)),3)
        self.assertEqual(select_pairs({'pairs':pairs},.3),[])
        with self.assertRaises(ValueError): select_pairs({'pairs':pairs},.001)
