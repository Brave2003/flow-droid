"""Screen-only ablation must not disable unrelated Gaussian pruning."""
import copy
import unittest
from unittest.mock import patch
import torch
from src import config
from src.flow_droid.mapping.u2d_runtime import validate_config
from test_flow4d_screen_prune import _CpuAllocations, _bindings, _fixture

class ScreenRadiusOptionTests(unittest.TestCase):
    def test_default_and_explicit_true_preserve_same_topology_and_adam(self):
        with _CpuAllocations(), torch.random.fork_rng(devices=[]):
            models=[]
            for enabled in (None,True):
                model,_=_fixture('gmm',scales=[.005,.005,.08,.005],
                    radii=[30.,2.,30.,2.],gradients=[0.,1.,1.,0.])
                if enabled is not None:
                    model.config['model_params']['screen_radius_pruning']=enabled
                torch.manual_seed(71)
                model.densify_and_prune(.5,.1,1.,20.)
                models.append(model)
            left,right=models
            torch.testing.assert_close(left.unique_kfIDs,right.unique_kfIDs,rtol=0,atol=0)
            for name,param in _bindings(left).items():
                torch.testing.assert_close(param,_bindings(right)[name],rtol=0,atol=0)
            for a,b in zip(left.optimizer.param_groups,right.optimizer.param_groups):
                self.assertEqual(a['name'],b['name'])
                sa=left.optimizer.state.get(a['params'][0],{})
                sb=right.optimizer.state.get(b['params'][0],{})
                self.assertEqual(sa.keys(),sb.keys())
                for key in sa:
                    torch.testing.assert_close(sa[key],sb[key],rtol=0,atol=0)

    def test_screen_switch_keeps_world_and_opacity_pruning_with_reason_counts(self):
        # ID 10,15 screen only static; 11 world only dynamic; 12 opacity only
        # dynamic; 13 both screen and world dynamic; 14 survives all gates.
        for enabled, expected, removed in ((True,[14],{'static':2,'dynamic':3}),
                                           (False,[10,14,15],{'static':0,'dynamic':3})):
            with self.subTest(enabled=enabled), _CpuAllocations():
                model, _ = _fixture('gmm',scales=[.005,.2,.005,.2,.005,.005],
                    radii=[30.,2.,2.,30.,2.,30.],gradients=[0.]*6,
                    opacities=[.95,.95,.05,.95,.95,.95])
                model.config['model_params']['screen_radius_pruning']=enabled
                model.densify_and_prune(.5,.1,1.,20.)
                self.assertEqual(model.unique_kfIDs.tolist(),expected)
                self.assertTrue(hasattr(model,'pruning_events'),'pruning reasons must be retained')
                stats=model.pruning_events[-1]
                self.assertEqual(stats['screen_candidates'],{'static':2,'dynamic':1})
                self.assertEqual(stats['screen_only_candidates'],{'static':2,'dynamic':0})
                self.assertEqual(stats['screen_only_removed'],{'static':2 if enabled else 0,'dynamic':0})
                self.assertEqual(stats['union_removed'],removed)
                self.assertEqual(stats['world_candidates'],{'static':0,'dynamic':2})
                self.assertEqual(stats['opacity_candidates'],{'static':0,'dynamic':1})
                for group in model.optimizer.param_groups:
                    p=group['params'][0];state=model.optimizer.state.get(p,{})
                    if state:
                        self.assertEqual(state['exp_avg'].shape,p.shape)
                        self.assertEqual(state['exp_avg_sq'].shape,p.shape)

    def test_invalid_boolean_rejected_at_entry_before_cuda(self):
        base=config.load_config('configs/flow_droid/suite_full/bonn_synchronous2.yaml')
        for value in ('false',0,1,None,[],.5):
            with self.subTest(value=value):
                candidate=copy.deepcopy(base)
                candidate['mapping']['flow4d']['screen_radius_pruning']=value
                with patch('pathlib.Path.is_file',return_value=True):
                    with self.assertRaisesRegex(ValueError,'screen_radius_pruning'):
                        validate_config(candidate)
                self.assertFalse(torch.cuda.is_initialized())
        for value in (True,False):
            candidate=copy.deepcopy(base)
            candidate['mapping']['flow4d']['screen_radius_pruning']=value
            with patch('pathlib.Path.is_file',return_value=True):validate_config(candidate)

    def test_matched_configs_differ_only_in_screen_radius_switch(self):
        base='configs/flow_droid/screen_pruning_20261031/'
        control=config.load_config(base+'control.yaml')
        candidate=config.load_config(base+'candidate.yaml')
        self.assertIs(control['mapping']['flow4d'].pop('screen_radius_pruning'), True)
        self.assertIs(candidate['mapping']['flow4d'].pop('screen_radius_pruning'), False)
        self.assertEqual(control,candidate)

if __name__=='__main__':unittest.main()
