"""CPU contract for independent opacity time basis and guarded source evidence."""
import unittest
import torch
from test_flow4d_screen_prune import _CpuAllocations, _fixture

class OpacityTailTests(unittest.TestCase):
    def model(self):
        with _CpuAllocations():
            return _fixture('gmm', scales=[.01,.02,.2,.3], radii=[1.]*4, gradients=[0.]*4)[0]

    def test_basis_clone_preserves_all_frames_and_rotation(self):
        m=self.model(); original=[(m.get_gmm_opacity(t).detach().clone(),m.get_gmm_rotation(t).detach().clone()) for t in range(20)]
        m.enable_independent_opacity()
        for t,(alpha,rotation) in enumerate(original):
            self.assertTrue(torch.equal(m.get_gmm_opacity(t),alpha));self.assertTrue(torch.equal(m.get_gmm_rotation(t),rotation))
        with torch.no_grad():m._gmm_opacity_means.add_(1.)
        self.assertTrue(torch.equal(m.get_gmm_rotation(9),original[9][1]))

    def test_checkpoint_rejects_incomplete_opacity_basis(self):
        from src.flow_droid.mapping.checkpoint import validate_opacity_basis
        m=self.model()
        with self.assertRaises(ValueError):
            validate_opacity_basis({'state': {'dygs':m.dygs, '_gmm_means':m._gmm_means, '_gmm_scales':m._gmm_scales, '_gmm_opacity_means':m._gmm_means}})

    def test_legacy_schema_with_new_or_old_basis_fails_closed(self):
        from src.flow_droid.mapping.checkpoint import validate_opacity_basis
        m=self.model()
        with self.assertRaises(ValueError):
            validate_opacity_basis({'schema':'flow4d-reference.v1','state':{'_opacity_gmm_means':m._gmm_means}})
        with self.assertRaises(ValueError):
            validate_opacity_basis({'schema':'flow4d-reference.opacity.v1','state':{'dygs':m.dygs,'_gmm_means':m._gmm_means,'_gmm_scales':m._gmm_scales}})

    def test_topology_mutations_refused_after_basis_enable(self):
        m=self.model();m.enable_independent_opacity()
        for action in (lambda:m.prune_points(torch.zeros(len(m.dygs),dtype=torch.bool)),
                       lambda:m.densify_and_clone(torch.zeros(len(m.dygs),1),1.,1.),
                       lambda:m.densify_and_split(torch.zeros(len(m.dygs),1),1.,1.)):
            with self.assertRaisesRegex(RuntimeError, 'topology'):
                action()

    def test_camera_snapshot_detects_exposure_and_depth_change(self):
        from scripts.refine_opacity_tail import camera_snapshot
        from types import SimpleNamespace
        import numpy as np
        c=SimpleNamespace(uid=1, exposure_a=torch.tensor([0.]), depth=np.ones((2,2),dtype=np.float32))
        before=camera_snapshot(c)
        c.exposure_a.add_(1.);self.assertNotEqual(before, camera_snapshot(c))
        c.exposure_a.sub_(1.);c.depth[0,0]=0.;self.assertNotEqual(before,camera_snapshot(c))

    def test_opacity_only_schedule_without_spatial_group_is_noop(self):
        m=self.model()
        with m.opacity_only_refinement():
            rates=[g['lr'] for g in m.optimizer.param_groups]
            self.assertIsNone(m.update_learning_rate(1))
            self.assertEqual(rates,[g['lr'] for g in m.optimizer.param_groups])

    def test_fresh_adam_only_opacity_groups_and_exception_restores(self):
        m=self.model();old=m.optimizer; before=[p.detach().clone() for group in old.param_groups for p in group['params']]; params=[p for group in old.param_groups for p in group['params']]; flags=[p.requires_grad for p in params]
        with self.assertRaisesRegex(RuntimeError,'stop'):
            with m.opacity_only_refinement():
                self.assertIsNot(m.optimizer,old)
                self.assertEqual({g['name'] for g in m.optimizer.param_groups},{'gmm_logits','gmm_amp','gmm_opacity_means','gmm_opacity_scales'})
                m.get_gmm_opacity(9).sum().backward();m.optimizer.step()
                raise RuntimeError('stop')
        self.assertIs(m.optimizer,old);self.assertEqual(flags,[p.requires_grad for p in params])
        for group in old.param_groups:
            if group['name'] not in ('gmm_logits','gmm_amp','gmm_opacity_means','gmm_opacity_scales'):
                for p in group['params']:
                    for original,oldp in zip(before,params):
                        if oldp is p:self.assertTrue(torch.equal(p,original))

if __name__=='__main__':unittest.main()
