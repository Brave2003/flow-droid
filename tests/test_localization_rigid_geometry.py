import unittest
import numpy as np
import torch
from src.flow_droid.tracking.rigid_geometry import estimate_rigid_transform, geometry_evidence

class RigidGeometryTests(unittest.TestCase):
    def setUp(self):
        self.h=self.w=80;self.k=np.array([80.,80.,40.,40.]);self.d=torch.full((80,80),2.);self.f=torch.zeros(2,80,80);self.b=torch.zeros_like(self.f)
    def test_translation_source_to_target_and_inverse(self):
        self.f[0]=4;self.b[0]=-4
        result=estimate_rigid_transform(self.d,self.d,self.f,self.b,self.k)
        self.assertIsNotNone(result['transform']);np.testing.assert_allclose(result['transform'][:3,3],[.1,0,0],atol=.01)
        reverse=estimate_rigid_transform(self.d,self.d,self.b,self.f,self.k)
        np.testing.assert_allclose(reverse['transform']@result['transform'],np.eye(4),atol=.01)
    def test_rotation_and_outlier_foreground(self):
        y,x=torch.meshgrid(torch.arange(80),torch.arange(80),indexing='ij')
        self.f[0]=80-y-x;self.f[1]=x-y;self.b[0]=y-x;self.b[1]=80-x-y
        self.f[:,25:45,25:45]=0;self.b[:,25:45,25:45]=0
        r=estimate_rigid_transform(self.d,self.d,self.f,self.b,self.k)
        self.assertIsNotNone(r['transform']);np.testing.assert_allclose(r['transform'][:3,:3],[[0,-1,0],[1,0,0],[0,0,1]],atol=.03)
    def test_missing_depth_and_unobserved_are_unknown(self):
        z=torch.zeros_like(self.d);r=estimate_rigid_transform(z,z,self.f,self.b,self.k);self.assertIsNone(r['transform'])
        e=geometry_evidence(self.d,z,self.f,self.b,self.k,np.eye(4));self.assertFalse(bool(e['support'].any()));self.assertFalse(bool(e['conflict'].any()))
    def test_conflict_is_only_reliable_and_midrange_is_unknown(self):
        self.f[0]=4;self.b[0]=-4
        e=geometry_evidence(self.d,self.d,self.f,self.b,self.k,np.eye(4));self.assertTrue(bool(e['conflict'][30,30]));self.assertTrue(bool(e['support'][30,30]))
        self.f[0]=2;self.b[0]=-2
        e=geometry_evidence(self.d,self.d,self.f,self.b,self.k,np.eye(4));self.assertFalse(bool(e['support'][30,30]));self.assertFalse(bool(e['conflict'][30,30]))
    def test_inconsistent_flow_and_foreground_occlusion_are_unknown(self):
        self.f[0]=4;self.b[0]=0
        e=geometry_evidence(self.d,self.d,self.f,self.b,self.k,np.eye(4));self.assertFalse(bool(e['support'][30,30]))
        self.b[0]=-4; nearer=torch.full_like(self.d,1.)
        e=geometry_evidence(self.d,nearer,self.f,self.b,self.k,np.eye(4));self.assertFalse(bool(e['support'][30,30]))

if __name__=='__main__':unittest.main()
