import unittest
import copy
from types import SimpleNamespace
import numpy as np
import torch
from src.flow_droid.tracking.geometric_frontend import GeometryFrontend, get_geometry_frontend

class GeometryFrontendTests(unittest.TestCase):
    def test_disabled_lazy_helper_preserves_weight(self):
        video=SimpleNamespace(); h=get_geometry_frontend(video,{'tracking':{'localization_experiments':{}}});w=torch.rand(1,1,3,4,2)
        self.assertTrue(torch.equal(h.calibrate_weights(None,w,torch.tensor([0]),torch.tensor([1])),w))
        self.assertIsNone(h.estimator)
    def test_unknown_preserves_weight_conflict_only_decreases(self):
        video=SimpleNamespace(timestamp=torch.tensor([10.,11.]),images=torch.zeros(2,3,24,32),intrinsics=torch.tensor([[1.,1.,0.,0.]]*2),down_scale=8,slice_h=slice(3,None,8),slice_w=slice(3,None,8),localization_sensor_depths={10:torch.ones(24,32),11:torch.ones(24,32)})
        h=GeometryFrontend(video,{'ba_weights':True});full=torch.zeros(24,32,dtype=torch.bool);full[3,3]=True
        h.pair_evidence=lambda *args,**kw:{'conflict':full,'support':full,'transform':None,'summary':{}}
        w=torch.ones(1,1,3,4,2);out=h.calibrate_weights(None,w,torch.tensor([0]),torch.tensor([1]))
        self.assertLess(out[0,0,0,0,0],1);self.assertEqual(float(out[0,0,1,1,0]),1);self.assertTrue(torch.equal(w,torch.ones_like(w)))

    def test_bootstrap_uses_source_to_target_and_keeps_anchor(self):
        video=SimpleNamespace(timestamp=torch.tensor([10.,11.,12.]),poses=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]*3))
        h=GeometryFrontend(video,{'bootstrap':True});T=np.eye(4);T[0,3]=.1
        h._pair_indices=lambda i,j:{'transform':T,'summary':{'status':'accepted'}}
        before=video.poses[0].clone();self.assertEqual(h.bootstrap(3)['updated'],2)
        self.assertTrue(torch.equal(video.poses[0],before));self.assertAlmostEqual(float(video.poses[1,0]),.1,places=6);self.assertAlmostEqual(float(video.poses[2,0]),.2,places=6)

    def test_unknown_pair_stops_bootstrap_chain(self):
        video=SimpleNamespace(timestamp=torch.tensor([1.,2.,3.]),poses=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]*3))
        h=GeometryFrontend(video,{'bootstrap':True});h._pair_indices=lambda i,j:{'transform':None,'summary':{'status':'unknown'}}
        self.assertEqual(h.bootstrap(3)['updated'],0);self.assertTrue(torch.equal(video.poses,torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]*3)))

    def test_middle_pair_failure_rolls_back_complete_bootstrap(self):
        original=torch.tensor([[0.,0.,0.,0.,0.,0.,1.],[.04,0.,0.,0.,0.,0.,1.],[.09,0.,0.,0.,0.,0.,1.]])
        video=SimpleNamespace(timestamp=torch.tensor([1.,2.,3.]),poses=original.clone())
        h=GeometryFrontend(video,{'bootstrap':True});T=np.eye(4);T[0,3]=.1
        h._pair_indices=lambda i,j:{'transform':T if j==1 else None,'summary':{'status':'accepted' if j==1 else 'unknown'}}
        report=h.bootstrap(3);self.assertEqual(report['updated'],0);self.assertEqual(report['failed'],1)
        torch.testing.assert_close(video.poses,original,atol=0,rtol=0)

    def test_missing_sensor_depth_stays_unknown_without_initializing_raft(self):
        h=GeometryFrontend(SimpleNamespace(),{'information_keyframes':True})
        image=torch.zeros(3,24,32)
        ev=h.pair_evidence(image,image,None,None,torch.tensor([10.,10.,16.,12.]),key=(1,2))
        self.assertIsNone(h.estimator);self.assertIsNone(ev['transform']);self.assertFalse(bool(ev['support'].any()))
        self.assertNotIn((1,2),h.cache)

    def test_information_only_can_use_injected_estimator(self):
        calls=[]
        def flow(a,b): calls.append(1);return torch.zeros(2,80,80)
        h=GeometryFrontend(SimpleNamespace(),{'information_keyframes':True},estimator=flow)
        image=torch.zeros(3,80,80);depth=torch.full((80,80),2.)
        ev=h.pair_evidence(image,image,depth,depth,torch.tensor([80.,80.,40.,40.]),key=(10,11))
        self.assertIsNotNone(ev['transform']);self.assertEqual(len(calls),2)
        h.pair_evidence(image,image,depth,depth,torch.tensor([80.,80.,40.,40.]),key=(10,11));self.assertEqual(len(calls),2)

    def test_shallow_snapshot_never_reuses_helper_bound_to_live_video(self):
        live=SimpleNamespace(timestamp=torch.tensor([10.,20.,30.]),counter=SimpleNamespace(value=3),
                             localization_sensor_depths={10:torch.ones(2,2),20:torch.ones(2,2),30:torch.ones(2,2)})
        cfg={'tracking':{'localization_experiments':{'ba_weights':True}}}
        original=get_geometry_frontend(live,cfg);snapshot=copy.copy(live)
        snapshot._mapping_snapshot=True;snapshot.timestamp=torch.tensor([10.,30.,0.]);snapshot.counter=SimpleNamespace(value=2)
        helper=get_geometry_frontend(snapshot,cfg)
        self.assertIsNot(helper,original);self.assertIs(helper.video,snapshot);self.assertIs(original.video,live)
        self.assertEqual(set(snapshot.localization_sensor_depths),{10,30})
        self.assertEqual(set(live.localization_sensor_depths),{10,20,30})
        self.assertIs(snapshot.localization_sensor_depths[10],live.localization_sensor_depths[10])
        snapshot.timestamp[2]=20.;snapshot.counter.value=3
        self.assertIs(get_geometry_frontend(snapshot,cfg),helper)
        self.assertEqual(set(snapshot.localization_sensor_depths),{10,20,30})

if __name__=='__main__':unittest.main()
