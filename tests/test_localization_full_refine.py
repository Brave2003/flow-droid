import unittest
import numpy as np
import torch
from types import SimpleNamespace
from scripts.refine_localization_full_trajectory import refine_all_frames, static_depth_candidates

class FullFrameRefineTests(unittest.TestCase):
    def test_every_frame_optimized_including_nonkeyframes_and_fallback(self):
        poses=np.repeat(np.eye(4)[None],4,axis=0); seen=[]
        def optimize(frame,source):
            seen.append(frame); candidate=source.copy();candidate[0,3]+=.01
            return {'accepted':frame!=2,'c2w':candidate,'support':100 if frame!=2 else 0,'reason':'accepted' if frame!=2 else 'no_support'}
        out,rows=refine_all_frames(poses,optimize)
        self.assertEqual(seen,[0,1,2,3]);self.assertEqual([x['accepted'] for x in rows],[True,True,False,True]);self.assertEqual(float(out[2,0,3]),0.);self.assertAlmostEqual(float(out[1,0,3]),.01)
    def test_invalid_candidate_and_exception_not_silently_accepted(self):
        poses=np.eye(4)[None]
        def invalid(i,p): return {'accepted':True,'c2w':np.full((4,4),np.nan),'support':5}
        with self.assertRaises(ValueError):refine_all_frames(poses,invalid)
        def broken(i,p):raise RuntimeError('bad optimizer')
        with self.assertRaisesRegex(RuntimeError,'bad optimizer'):refine_all_frames(poses,broken)
    def test_rejected_candidate_cannot_change_source_pose(self):
        poses=np.eye(4)[None];out,rows=refine_all_frames(poses,lambda i,p:{'accepted':False,'c2w':np.full((4,4),np.nan),'support':0,'reason':'unobservable'})
        np.testing.assert_array_equal(out,poses);self.assertTrue(rows[0]['fallback'])

    def test_static_map_candidate_mask_excludes_holes_and_outliers(self):
        from scipy.spatial import cKDTree
        d=np.ones((12,12));d[4,4]=0
        # Pixel (8,8) backprojects to (0,0,1), supported in the static map.
        mask=static_depth_candidates(d,[10.,10.,8.,8.],np.eye(4),cKDTree([[0.,0.,1.]]),stride=4)
        self.assertTrue(mask[8,8]);self.assertFalse(mask[4,4]);self.assertFalse(mask[4,8])

    def test_real_single_frame_window_moves_and_keeps_map(self):
        from scipy.spatial import cKDTree
        from src.flow_droid.mapping.geometric_pose_window import observation_from_camera, optimize_geometric_window
        y,x=np.mgrid[4:76:4,4:76:4];depth=np.full((80,80),2.);xyz=np.stack(((x-40)*.1,(y-40)*.1,np.full_like(x,2)),axis=-1).reshape(-1,3).astype(float)
        source=np.eye(4);source[0,3]=.02;mask=static_depth_candidates(depth,[20.,20.,40.,40.],source,cKDTree(xyz));w2c=torch.from_numpy(np.linalg.inv(source))
        camera=SimpleNamespace(uid=1,depth=depth,motion_mask=torch.from_numpy(mask),fx=20.,fy=20.,cx=40.,cy=40.,source_w2c=w2c,w2c=w2c.clone())
        obs=observation_from_camera(camera);points=torch.from_numpy(xyz);before=points.clone(); poses,report=optimize_geometric_window([obs],points,anchor_uid=None,fixed_uids=())
        self.assertEqual(report['status'],'optimized');self.assertGreater(report['accepted_steps'],0);self.assertLess(abs(float(poses[1][0,3])),.02);torch.testing.assert_close(points,before)

if __name__=='__main__':unittest.main()
