import unittest
from types import SimpleNamespace
import torch
from src.flow_droid.mapping.nonrigid_evidence import (temporal_bidirectional_score,
    initialize_camera_evidence, refresh_camera_evidence, update_camera_uncertainty,
    classify_nonrigid, clear_camera_evidence)


class BidirectionalScoreTests(unittest.TestCase):
    def test_persistent_rigid_correction_and_unknown(self):
        u=torch.zeros(5,5,dtype=torch.bool); flow=torch.zeros(2,5,5)
        rigid=torch.ones(5,5,dtype=torch.uint8); unknown=torch.zeros_like(rigid)
        streak=torch.zeros_like(rigid); protected=torch.zeros_like(u)
        for i in range(3):
            mask,streak,protected=temporal_bidirectional_score(u,rigid,streak,protected,flow)
            self.assertEqual(bool(mask[2,2]),i==2)
        mask,streak,protected=temporal_bidirectional_score(u,unknown,streak,protected,flow)
        self.assertFalse(bool(mask[2,2])); self.assertEqual(int(streak[2,2]),0)

    def test_known_motion_protects_person_after_stopping(self):
        u=torch.zeros(5,5,dtype=torch.bool);flow=torch.zeros(2,5,5)
        state=torch.ones(5,5,dtype=torch.uint8);state[2,2]=2
        mask,streak,protected=temporal_bidirectional_score(u,state,torch.zeros_like(state),torch.zeros_like(u),flow)
        self.assertFalse(bool(mask[2,2]));self.assertTrue(bool(protected[2,2]))
        state[2,2]=1
        for _ in range(6): mask,streak,protected=temporal_bidirectional_score(u,state,streak,protected,flow)
        self.assertFalse(bool(mask[2,2]))

    def test_backward_flow_warps_history_and_border_is_unknown(self):
        u=torch.zeros(5,5,dtype=torch.bool);state=torch.ones(5,5,dtype=torch.uint8)
        flow=torch.zeros(2,5,5);flow[0]=1
        streak=torch.zeros_like(state);streak[2,3]=2
        mask,next_streak,_=temporal_bidirectional_score(u,state,streak,torch.zeros_like(u),flow)
        self.assertTrue(bool(mask[2,2]));self.assertEqual(int(next_streak[2,2]),3)
        self.assertFalse(bool(mask[2,4]))

    def test_nonrigid_promotes_static_and_unknown_preserves_u(self):
        u=torch.ones(5,5,dtype=torch.bool);state=torch.zeros(5,5,dtype=torch.uint8);state[2,2]=2
        mask,_,_=temporal_bidirectional_score(u,state,torch.zeros_like(state),torch.zeros_like(u),torch.zeros(2,5,5))
        self.assertFalse(bool(mask[2,2]));self.assertTrue(bool(mask[1,1]))

    def test_unknown_uncertainty_is_never_corrected_to_static(self):
        u=torch.zeros(5,5,dtype=torch.bool); state=torch.ones(5,5,dtype=torch.uint8)
        known=torch.ones_like(u);known[2,2]=False
        mask,_,_=temporal_bidirectional_score(u,state,torch.full_like(state,2),
                                              torch.zeros_like(u),torch.zeros(2,5,5),known)
        self.assertFalse(bool(mask[2,2]));self.assertTrue(bool(mask[1,1]))

    def test_refresh_cannot_consume_future_history_and_revision_does_not_drop_correction(self):
        def camera(uid):
            return SimpleNamespace(uid=uid, R=torch.eye(3), T=torch.zeros(3),
                fx=10., fy=10., cx=0., cy=0., depth=torch.ones(7,7).numpy())
        prev,cur=camera(1),camera(2); high_u=torch.zeros(7,7,dtype=torch.bool)
        initialize_camera_evidence(prev,high_u,9); initialize_camera_evidence(cur,high_u,2)
        cur.u_known_mask=torch.ones_like(high_u)
        flow=torch.zeros(2,7,7)
        with self.assertRaisesRegex(ValueError,'not yet available'):
            refresh_camera_evidence(cur,prev,(flow,flow),8,bidirectional_score=True)
        prev.evidence_available_frame=1;prev.rigid_streak[:]=2
        refresh_camera_evidence(cur,prev,(flow,flow),2,bidirectional_score=True)
        self.assertTrue(bool(cur.motion_mask[3,3]))
        update_camera_uncertainty(cur,high_u,3)
        self.assertTrue(bool(cur.motion_mask[3,3]))
        refresh_camera_evidence(cur,prev,None,4,bidirectional_score=True)
        self.assertFalse(bool(cur.motion_mask[3,3]))

    def test_compensated_rotation_stays_rigid(self):
        h=w=9; d=torch.ones(h,w); yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
        current=SimpleNamespace(R=torch.eye(3),T=torch.zeros(3),fx=10.,fy=10.,cx=4.,cy=4.)
        previous=SimpleNamespace(R=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]),
                                 T=torch.zeros(3),fx=10.,fy=10.,cx=4.,cy=4.)
        backward=torch.stack((4-yy-xx+4,xx-yy)).float()
        forward=torch.stack((yy-xx,4-xx-yy+4)).float()
        state=classify_nonrigid(d,d,forward,backward,current,previous)
        self.assertEqual(int(state[3,4]),1)

    def test_missing_flow_breaks_history_before_next_observation(self):
        def camera(uid):
            c=SimpleNamespace(uid=uid,R=torch.eye(3),T=torch.zeros(3),fx=10.,fy=10.,cx=0.,cy=0.,depth=torch.ones(7,7).numpy())
            initialize_camera_evidence(c,torch.zeros(7,7,dtype=torch.bool),uid)
            c.u_known_mask=torch.ones(7,7,dtype=torch.bool)
            return c
        prev,missing,next_camera=camera(1),camera(2),camera(3)
        prev.rigid_streak[:]=2;missing.rigid_streak[:]=2;missing.motion_protected[:]=True
        flow=torch.zeros(2,7,7)
        refresh_camera_evidence(missing,prev,None,2,bidirectional_score=True)
        self.assertFalse(bool(missing.rigid_streak.any()))
        self.assertFalse(bool(missing.motion_protected.any()))
        refresh_camera_evidence(next_camera,missing,(flow,flow),3,bidirectional_score=True)
        self.assertEqual(int(next_camera.rigid_streak[3,3]),1)
        self.assertFalse(bool(next_camera.motion_mask[3,3]))
        next_camera.rigid_streak[:]=2;next_camera.motion_protected[:]=True
        clear_camera_evidence(next_camera,4)
        self.assertFalse(bool(next_camera.rigid_streak.any()))
        self.assertFalse(bool(next_camera.motion_protected.any()))

if __name__=='__main__': unittest.main()
