import unittest
import tempfile
from pathlib import Path
import torch


class FourierTests(unittest.TestCase):
    def test_calibrated_initial_gate_is_not_saturated(self):
        from src.flow_droid.mapping.temporal import FourierTemporal
        model=FourierTemporal(2,100,'cpu',opacity_bias=.4)
        model.bind(model.new_values(1,0.))
        value=model.opacity(torch.ones(1,1),torch.ones(1,dtype=torch.bool),50)
        self.assertAlmostEqual(float(value),float(torch.tensor(.4).sigmoid()),places=6)
        with self.assertRaises(ValueError):FourierTemporal(2,100,'cpu',opacity_bias=float('nan'))

    def test_checkpoint_cannot_change_fourier_capacity(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'map.pt'
            torch.save(dict(schema='flow4d-reference.v1',refinement_completed=False,
                            options=dict(temporal_model='fourier',fourier_order=2)),path)
            with self.assertRaisesRegex(ValueError,'capacity'):
                load_map(path,Path(directory)/'out','cpu',overrides={'fourier_order':3})

    def test_birth_gating_identity_rotation_and_zero_gradients(self):
        from src.flow_droid.mapping.temporal import FourierTemporal
        model=FourierTemporal(2,100,'cpu')
        model.bind({k:torch.nn.Parameter(v,requires_grad=k!='fourier_birth')
                    for k,v in model.new_values(1,.2).items()})
        base=torch.tensor([[.5],[.6]])
        dynamic=torch.tensor([True,False])
        self.assertEqual(float(model.opacity(base,dynamic,19)[0]),0.)
        self.assertGreater(float(model.opacity(base,dynamic,20)[0]),.49)
        rotations=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
        result=model.rotation(rotations,dynamic,40)
        torch.testing.assert_close(result,rotations)
        (result[:,1].sum()+model.opacity(base,dynamic,40).sum()).backward()
        self.assertTrue(all(p.grad is None or bool(p.grad.isfinite().all()) for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),20)
        with self.assertRaisesRegex(ValueError,'row'):
            model.opacity(base,torch.ones(2,dtype=torch.bool),40)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA Fourier lifecycle required')
class FourierLifecycleTests(unittest.TestCase):
    def test_fourier_render_clone_split_empty_prune_and_checkpoint(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            backend=Flow4DBackend(dict(init_iterations=2,iterations=2,temporal_model='fourier',
                                      fourier_order=2,sampling_seed=43,pcd_downsample_init=4),
                                  'cuda',directory,nframes=30,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            depth=torch.ones(16,16,device='cuda');u=depth*.1;u[:,8:]=.9
            backend.step(0,camera(),torch.ones(3,16,16,device='cuda')*.5,depth,u)
            gs=backend.gaussians
            self.assertFalse(gs.use_gmm)
            self.assertFalse(any(g['name'].startswith('gmm') for g in gs.optimizer.param_groups))
            before=backend.render(0)['render'].detach()
            with torch.no_grad():gs.fourier.fields['opacity_bias'].fill_(-10.)
            after=backend.render(0)['render']
            self.assertGreater(float((before-after).abs().max()),.01)
            after.sum().backward();gs.optimizer.step();gs.optimizer.zero_grad(set_to_none=True)
            old=int(gs.dygs.sum());self.assertGreater(old,0)
            with torch.no_grad():
                gs._scaling.fill_(-6.)
                gs.densify_and_clone(torch.ones(len(gs.get_xyz),1,device='cuda'),.01,6.)
            self.assertEqual(int(gs.dygs.sum()),2*old)
            for p in gs.fourier.parameters():self.assertEqual(len(p),2*old)
            with torch.no_grad():
                gs._scaling.fill_(0.)
                gs.densify_and_split(torch.ones(len(gs.get_xyz),device='cuda'),.01,6.)
            self.assertEqual(int(gs.dygs.sum()),4*old)
            for p in gs.fourier.parameters():self.assertEqual(len(p),4*old)
            backend.save()
            restored=load_map(Path(directory)/'flow4d_map.pt',Path(directory)/'restored','cuda',
                              trainable=True,flow_estimator=lambda a,b:torch.zeros_like(a[:2]))
            torch.testing.assert_close(backend.render(0)['render'],restored.render(0)['render'])
            for a,b in zip(gs.fourier.parameters(),restored.gaussians.fourier.parameters()):
                torch.testing.assert_close(a,b)
                for key,value in gs.optimizer.state.get(a,{}).items():
                    torch.testing.assert_close(value,restored.gaussians.optimizer.state[b][key])
            with torch.no_grad():gs.prune_points(gs.dygs.clone(),torch.ones(int(gs.dygs.sum()),dtype=torch.bool,device='cuda'))
            for p in gs.fourier.parameters():self.assertEqual(len(p),0)
            self.assertEqual(int(gs.dygs.sum()),0)


if __name__=='__main__':
    unittest.main()
