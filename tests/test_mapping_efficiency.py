"""Bounded resource use and analytical sparse-supervision regressions."""
import unittest
import tempfile
from types import SimpleNamespace

import torch


class EfficiencyTests(unittest.TestCase):
    def test_contribution_history_protects_unborn_and_untouched_points(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.efficiency import ContributionFilter
        backend=Flow4DBackend.__new__(Flow4DBackend)
        backend.device=torch.device('cpu');backend.contribution=ContributionFilter()
        xyz=torch.tensor([[0.,0.,2.],[.1,0.,2.]])
        backend.gaussians=SimpleNamespace(get_xyz=xyz,_xyz=xyz,dygs=torch.ones(2,dtype=torch.bool),
                                          unique_kfIDs=torch.tensor([0,10]))
        camera=SimpleNamespace(R=torch.eye(3),T=torch.zeros(3),fx=20.,fy=20.,cx=8.,cy=8.,
                               image_width=16,image_height=16,depth=(torch.ones(16,16)*2).numpy(),
                               original_image=torch.ones(3,16,16)*.5,exposure_a=torch.tensor(0.),exposure_b=torch.tensor(0.))
        package=dict(render=camera.original_image,visibility_filter=torch.ones(2,dtype=torch.bool),
                     n_touched=torch.tensor([1,0]))
        for frame in [0,1]:
            camera.uid=frame;backend.observe_contribution(camera,package,torch.zeros(2,3),0)
        self.assertEqual(backend.contribution.keep().tolist(),[False,True])

    def test_view_reweighting_does_not_inflate_densification_statistics(self):
        from src.flow_droid.mapping.reference.gaussian_model import GaussianModel
        model=SimpleNamespace(xyz_gradient_accum=torch.zeros(2,1),denom=torch.zeros(2,1))
        view=torch.zeros(2,3,requires_grad=True);view.grad=torch.ones(2,3)*3
        GaussianModel.add_densification_stats(model,view,torch.ones(2,dtype=torch.bool),gradient_scale=1/3)
        torch.testing.assert_close(model.xyz_gradient_accum,torch.ones(2,1)*2**.5)
        torch.testing.assert_close(view.grad,torch.ones(2,3)*3)

    def test_shortened_hybrid_budget_keeps_a_dense_dynamic_correction(self):
        from src.flow_droid.mapping.efficiency import budget_exhausted
        dense=False
        for i in range(50):
            dense|=i>=25 and i%4==0
            if budget_exhausted(10.,i+1,50,1.,20,require_dense=True,dense_completed=dense):
                break
        self.assertEqual(i+1,29)

    def test_rejected_nonfinite_correspondences_have_finite_zero_gradients(self):
        from src.flow_droid.mapping.efficiency import sparse_projection_loss
        camera=SimpleNamespace(R=torch.eye(3),T=torch.zeros(3),fx=20.,fy=20.,cx=8.,cy=8.)
        source=torch.tensor([[0.,0.,2.],[0.,0.,2.]])
        target=torch.tensor([[0.,0.,2.],[float('nan'),0.,2.]],requires_grad=True)
        depth=torch.ones(16,16)*2;flow=torch.zeros(2,16,16)
        loss,n=sparse_projection_loss(source,target,camera,camera,depth,depth,flow,flow,depth.bool())
        loss.backward()
        self.assertEqual(n,1)
        self.assertTrue(bool(target.grad.isfinite().all()))
        target2=torch.tensor([[float('nan'),0.,2.]],requires_grad=True)
        loss,n=sparse_projection_loss(source[:1],target2,camera,camera,depth,depth,flow,flow,depth.bool())
        self.assertEqual(n,0)
        self.assertEqual(float(loss),0.)
        loss.backward();self.assertTrue(bool(target2.grad.isfinite().all()))

    def test_budget_does_not_stop_before_dynamic_stage(self):
        from src.flow_droid.mapping.efficiency import budget_exhausted
        self.assertFalse(budget_exhausted(10.,20,50,1.,20))
        self.assertTrue(budget_exhausted(10.,27,50,1.,20))
        self.assertFalse(budget_exhausted(10.,40,50,0.,20))

    def test_contribution_gate_needs_multiple_visible_views(self):
        from src.flow_droid.mapping.efficiency import ContributionFilter
        gate=ContributionFilter()
        gate.update('topology',0,torch.tensor([0.,.1,float('nan')]))
        self.assertEqual(gate.keep().tolist(),[True,True,True])
        gate.update('topology',1,torch.tensor([0.,.1,float('nan')]))
        self.assertEqual(gate.keep().tolist(),[False,True,True])
        gate.update('new_topology',0,torch.tensor([0.]))
        self.assertEqual(gate.keep().tolist(),[True])

    def test_lru_evicts_by_bytes_and_keeps_recent_values(self):
        from src.flow_droid.mapping.efficiency import TensorLRU
        cache=TensorLRU(32)
        cache.put('a',(torch.arange(4),))
        self.assertEqual(cache.bytes,32)
        self.assertTrue(torch.equal(cache.get('a')[0],torch.arange(4)))
        cache.put('b',(torch.ones(4),))
        self.assertIsNone(cache.get('a'))
        self.assertEqual(cache.bytes,16)
        cache.put('huge',(torch.zeros(100),))
        self.assertIsNone(cache.get('huge'))
        self.assertEqual(cache.bytes,16)

    def test_rotating_views_cover_window_and_keep_newest(self):
        from src.flow_droid.mapping.efficiency import rotating_views
        sequence=[rotating_views(list(range(8)),i,3) for i in range(7)]
        self.assertTrue(all(s[0]==0 and len(set(s))==3 for s in sequence))
        self.assertEqual(set(sum(sequence,[])),set(range(8)))
        self.assertEqual(rotating_views([1,2],4,0),[1,2])

    def test_sparse_projection_checks_visibility_and_offset_gradient(self):
        from src.flow_droid.mapping.efficiency import sparse_projection_loss
        camera=SimpleNamespace(R=torch.eye(3),T=torch.zeros(3),fx=20.,fy=20.,cx=8.,cy=8.,
                               image_width=16,image_height=16)
        source=torch.tensor([[0.,0.,2.]])
        offset=torch.tensor([[.05,0.,0.]],requires_grad=True)
        depth=torch.ones(16,16)*2
        forward=torch.zeros(2,16,16);forward[0]=1.
        loss,n=sparse_projection_loss(source,source+offset,camera,camera,depth,depth,
                                     forward,-forward,torch.ones_like(depth,dtype=torch.bool))
        self.assertEqual(n,1)
        loss.backward()
        self.assertLess(float(offset.grad[0,0]),0.)
        # An occluding measured foreground must not pull the hidden Gaussian.
        loss,n=sparse_projection_loss(source,source+offset,camera,camera,depth,depth*.5,
                                     forward,-forward,torch.ones_like(depth,dtype=torch.bool))
        self.assertEqual(n,0)
        self.assertEqual(float(loss),0.)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA mapping efficiency required')
class EfficiencyGPUTests(unittest.TestCase):
    def test_memory_mode_releases_graph_without_changing_updates(self):
        from pathlib import Path
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);flow=lambda a,b:torch.zeros_like(a[:2])
            original=Flow4DBackend(dict(init_iterations=2,iterations=4,sampling_seed=43,pcd_downsample_init=4),
                                  'cuda',root/'source',nframes=30,flow_estimator=flow)
            depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
            for frame in range(2):original.step(frame,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
            original.save()
            models=[load_map(root/'source/flow4d_map.pt',root/f'mode_{m}','cuda',trainable=True,
                             overrides={'memory_efficient':m,'image_cache_mb':0},flow_estimator=flow) for m in [False,True]]
            peaks=[]
            for model in models:
                exposure=[p for frame,c in model.viewpoints.items() if frame!=0 for p in (c.exposure_a,c.exposure_b)]
                model.keyframe_optimizers=torch.optim.Adam(exposure,lr=.01)
                model.keyframe_scheduler=torch.optim.lr_scheduler.ConstantLR(model.keyframe_optimizers,factor=1.)
                torch.manual_seed(43)
                start=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                model.map([1,0],iters=4,dynamic_network='offset')
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated()-start)
            torch.testing.assert_close(models[0].gaussians._xyz,models[1].gaussians._xyz,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(models[0].gaussians._opacity,models[1].gaussians._opacity,atol=1e-5,rtol=1e-5)
            self.assertLess(peaks[1],peaks[0])

    def test_geometry_birth_and_bounded_view_schedule_execute_on_real_backend(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=8,sampling_seed=43,
                                      pcd_downsample_init=4,profile_work=True,
                                      plane_weight=.1,rigidity_weight=.05,birth_pixel_scale=True,
                                      selective_birth=True,contribution_gate=True,memory_efficient=True,
                                      view_limit=2,history_views=0,refine_view_limit=2,refine_iterations=2,
                                      mapping_seconds=1e-9,minimum_mapping_iterations=1),
                                  'cuda',directory,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
            for frame in range(5):
                result=backend.step(frame,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
            self.assertEqual(result['iterations'],6)
            self.assertTrue(bool(backend.gaussians.get_xyz.isfinite().all()))
            self.assertLessEqual(backend.image_gpu_cache.bytes,32*1024**2)
            self.assertGreater(backend.image_gpu_cache.hits,0)
            backend.color_refinement(dynamic_network='offset')
            import json
            from pathlib import Path
            records=[json.loads(l) for l in (Path(directory)/'optimization.jsonl').read_text().splitlines()]
            self.assertTrue(all(len(r['window'])<=2 and not r['history'] for r in records))
            self.assertTrue((Path(directory)/'refinement_work.json').exists())

    def test_hybrid_reduces_flow_renders_and_cache_is_bounded(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from test_u2d_rendering import camera
        counts=[]
        for sparse in [False,True]:
            with tempfile.TemporaryDirectory() as directory:
                backend=Flow4DBackend(dict(init_iterations=2,iterations=8,sampling_seed=43,
                                          pcd_downsample_init=4,sparse_flow=sparse,
                                          profile_work=True,flow_cache_mb=1),
                                      'cuda',directory,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
                depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
                backend.step(0,camera(),torch.ones(3,16,16,device='cuda')*.4,depth,u)
                result=backend.step(1,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
                counts.append(result['work']['counts'].get('flow_renders',0))
                self.assertLessEqual(backend.flow_gpu_cache.bytes,1024**2)
                self.assertGreater(backend.flow_gpu_cache.hits,0)
                self.assertEqual(backend.viewpoints[0].original_image.device.type,'cpu')
                self.assertEqual(result['memory']['offset_bytes'],sum(p.numel()*p.element_size() for p in backend.gaussians._delta_xyz))
                if sparse:
                    self.assertGreater(result['work']['counts']['sparse_flow_pairs'],0)
                    self.assertGreater(result['work']['counts']['sparse_flow_valid_centers'],0)
        self.assertLess(counts[1],counts[0])


if __name__=='__main__':
    unittest.main()
