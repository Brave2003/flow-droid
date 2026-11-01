"""Physical footprint and empty-background guards for batched source-ray work."""
import unittest
import torch
from src.flow_droid.mapping.opacity_ray_tiles import prepare_tiles, ray_front_inverse
from src.flow_droid.mapping.opacity_ray_evidence import ray_ellipsoid_front

class RayTileTests(unittest.TestCase):
    def test_complete_footprint_out_of_view_near_plane_and_no_background(self):
        means=torch.tensor([[0.,0.,2.],[20.,0.,2.],[0.,0.,.2],[0.,0.,2.]],dtype=torch.float64)
        factors=torch.diag_embed(torch.tensor([[.1,.1,.1],[.1,.1,.1],[.1,.1,.1],[.01,.01,.01]],dtype=torch.float64))
        reliable=torch.zeros(5,5,dtype=torch.bool);reliable[0,0]=True
        tiles=prepare_tiles(means,factors,reliable,fx=10.,fy=10.,cx=2.,cy=2.,near=.01)
        self.assertEqual(tiles['boxes'][0].tolist(),[0,4,0,4])
        self.assertEqual(tiles['usable'].tolist(),[True,False,False,False])
        self.assertTrue(bool(tiles['numeric'][3]))

    def test_singular_ellipsoid_is_unknown_and_thin_valid_axis_survives(self):
        factors=torch.diag_embed(torch.tensor([[0.,0.,0.],[.001,.1,.01]],dtype=torch.float64))
        tiles=prepare_tiles(torch.tensor([[0.,0.,2.],[0.,0.,2.]],dtype=torch.float64),factors,torch.ones(5,5,dtype=torch.bool),fx=10.,fy=10.,cx=2.,cy=2.,near=.01)
        self.assertEqual(tiles['numeric'].tolist(),[False,True]);self.assertEqual(tiles['usable'].tolist(),[False,True])

    def test_batched_inverse_preserves_original_conditional_ray_decisions(self):
        generator=torch.Generator().manual_seed(43)
        factors=torch.randn(6,3,3,generator=generator,dtype=torch.float64)*.07+torch.eye(3,dtype=torch.float64)[None]*.1
        means=torch.tensor([[0.,0.,2.]],dtype=torch.float64).repeat(6,1)
        tiles=prepare_tiles(means,factors,torch.ones(9,9,dtype=torch.bool),fx=10.,fy=10.,cx=4.,cy=4.,near=.01)
        rays=torch.tensor([[0.,0.,1.],[.05,0.,1.],[-.1,.05,1.],[2.,0.,1.]],dtype=torch.float64)
        depth=torch.tensor([3.,2.2,2.5,5.],dtype=torch.float64)
        for row in range(6):
            old=ray_ellipsoid_front(rays,means[row],factors[row]@factors[row].T,depth)
            new=ray_front_inverse(rays,means[row],tiles['inverse'][row],depth)
            self.assertTrue(torch.equal(old,new))

if __name__=='__main__':unittest.main()
