"""CPU tests for the optional causal relative-motion prior."""
import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from src import config
from src.flow_droid.mapping import prebirth_pose as prior
from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
from src.flow_droid.mapping.u2d_runtime import validate_config
from src.utils.pose_utils import SE3_exp
from test_prebirth_pose import camera, CpuMap, translated_render


def pose(values):
    return SE3_exp(torch.tensor(values, dtype=torch.float64))


def assert_tree_equal(test, left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_tree_equal(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_tree_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class RelativePriorTests(unittest.TestCase):
    def require(self, name):
        self.assertTrue(hasattr(prior, name), f'missing relative prior API: {name}')
        return getattr(prior, name)

    def test_prediction_transports_previous_active_correction_and_detaches_sources(self):
        predict = self.require('relative_pose_prediction')
        current = pose([.1, -.05, .01, .03, .04, -.02]).requires_grad_()
        previous = pose([.04, .02, -.03, -.04, .03, .02]).requires_grad_()
        active = pose([.02, -.01, .04, .01, -.02, .03]).requires_grad_()
        predicted = predict(current, previous, active)
        torch.testing.assert_close(predicted, current @ torch.linalg.inv(previous) @ active)
        self.assertFalse(predicted.requires_grad)
        self.assertFalse(torch.allclose(predicted, current))

    def test_prior_uses_left_increment_and_is_world_gauge_invariant(self):
        predict = self.require('relative_pose_prediction')
        loss = self.require('relative_pose_prior')
        s0 = pose([.04, .02, -.03, -.04, .03, .02])
        s1 = pose([.1, -.05, .01, .03, .04, -.02])
        a0 = pose([.02, -.01, .04, .01, -.02, .03])
        a1 = pose([.09, -.045, .018, .04, .02, -.01])
        gauge = pose([.2, -.3, .5, .2, -.1, .15])
        view = SimpleNamespace(w2c=a1, cam_trans_delta=torch.tensor([.001, -.002, .0003], dtype=torch.float64),
                               cam_rot_delta=torch.tensor([.002, -.001, .0005], dtype=torch.float64))
        pred = predict(s1, s0, a0)
        residual = (SE3_exp(torch.cat((view.cam_trans_delta, view.cam_rot_delta))) @ a1) @ torch.linalg.inv(pred)
        expected = .5 * ((residual[:3, 3] / .005).square().sum() +
                         (residual[:3, :3] - torch.eye(3, dtype=torch.float64)).square().sum() / (2 * .005 ** 2))
        torch.testing.assert_close(loss(view, pred), expected)
        transformed = SimpleNamespace(w2c=a1 @ torch.linalg.inv(gauge), cam_trans_delta=view.cam_trans_delta,
                                      cam_rot_delta=view.cam_rot_delta)
        pred_transformed = predict(s1 @ torch.linalg.inv(gauge), s0 @ torch.linalg.inv(gauge),
                                   a0 @ torch.linalg.inv(gauge))
        torch.testing.assert_close(loss(transformed, pred_transformed), expected, atol=1e-9, rtol=1e-9)

    def test_prior_delta_autograd_matches_central_finite_differences_at_zero(self):
        loss = self.require('relative_pose_prior')
        view = SimpleNamespace(w2c=pose([.002, -.001, .003, .002, -.003, .001]),
            cam_trans_delta=torch.zeros(3, dtype=torch.float64, requires_grad=True),
            cam_rot_delta=torch.zeros(3, dtype=torch.float64, requires_grad=True))
        prediction = pose([-.001, .001, .002, -.001, .002, -.002])
        grads = torch.cat(torch.autograd.grad(loss(view, prediction), (view.cam_trans_delta, view.cam_rot_delta)))
        approx=[]
        for axis in range(6):
            def objective(value):
                delta=torch.zeros(6,dtype=torch.float64); delta[axis]=value
                trial=SimpleNamespace(w2c=view.w2c,cam_trans_delta=delta[:3],cam_rot_delta=delta[3:])
                return loss(trial,prediction)
            approx.append((objective(1e-7)-objective(-1e-7))/(2e-7))
        torch.testing.assert_close(grads, torch.stack(approx), atol=1e-5, rtol=1e-7)
        self.assertTrue(bool(torch.isfinite(grads).all()))
        self.assertGreater(float(grads[:3].norm()), 0)
        self.assertGreater(float(grads[3:].norm()), 0)

    def test_invalid_weight_rejected_before_cuda_initialization(self):
        for weight in (-1, float('nan'), float('inf'), -float('inf'), True, None, 'bad'):
            with self.subTest(weight=weight), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, 'relative.*weight'):
                    Flow4DBackend({'prebirth_pose_relative_prior_weight': weight}, 'cpu', directory, nframes=2)
                self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(self.require('validate_relative_prior_weight')(0), 0)
        self.assertEqual(self.require('validate_relative_prior_weight')(1), 1)

    def test_entry_preflight_rejects_invalid_weights_before_starting_slam(self):
        base = config.load_config('configs/flow_droid/suite_full/bonn_synchronous2.yaml')
        for weight in (-1,float('nan'),float('inf'),True,None,'bad'):
            with self.subTest(weight=weight):
                cfg=copy.deepcopy(base)
                cfg['mapping']['flow4d']['prebirth_pose_relative_prior_weight']=weight
                with patch('pathlib.Path.is_file',return_value=True):
                    with self.assertRaisesRegex(ValueError,'relative.*weight'):
                        validate_config(cfg)
                self.assertFalse(torch.cuda.is_initialized())
        for weight in (0,1):
            cfg=copy.deepcopy(base)
            cfg['mapping']['flow4d']['prebirth_pose_relative_prior_weight']=weight
            with patch('pathlib.Path.is_file',return_value=True):
                validate_config(cfg)

    def test_zero_weight_matches_legacy_and_positive_weight_keeps_inputs_unchanged(self):
        self.require('relative_pose_prior')
        def run(weight=None):
            view, model, previous = camera(), CpuMap(), camera(0)
            previous.source_w2c[0,3] = -.02
            previous.update_RT(torch.eye(3),torch.tensor([-.015,0,0]))
            source = view.source_w2c.clone()
            prev_source, prev_active = previous.source_w2c.clone(), previous.w2c.clone()
            prediction = prior.relative_pose_prediction(source, prev_source, prev_active)
            before_params=[p.detach().clone() for g in model.optimizer.param_groups for p in g['params']]
            before_opt=copy.deepcopy(model.optimizer.state_dict())
            kwargs={} if weight is None else dict(relative_prior_weight=weight,relative_prediction=prediction)
            result=prior.refine_prebirth_pose(view, model, lambda v: translated_render(v,model), iterations=15, **kwargs)
            assert_tree_equal(self, before_opt, model.optimizer.state_dict())
            for old, param in zip(before_params, (p for g in model.optimizer.param_groups for p in g['params'])):
                torch.testing.assert_close(old, param, atol=0, rtol=0)
            torch.testing.assert_close(view.source_w2c,source,atol=0,rtol=0)
            torch.testing.assert_close(previous.source_w2c,prev_source,atol=0,rtol=0)
            torch.testing.assert_close(previous.w2c,prev_active,atol=0,rtol=0)
            return result,view
        legacy, a = run()
        disabled, b = run(0)
        torch.testing.assert_close(a.w2c,b.w2c,atol=0,rtol=0)
        for field in ('status','fallback','updates','render_calls','objective_initial','objective_best','objective_last'):
            self.assertEqual(legacy[field],disabled[field])
        enabled, c = run(1)
        self.assertGreater(enabled['relative_prior_best'], 0)
        self.assertAlmostEqual(enabled['objective_best'],enabled['rgbd_best']+enabled['relative_prior_best'],places=6)
        self.assertLess(abs(float(c.T[0]) - .005), abs(float(a.T[0]) - .005))

    def test_best_pose_uses_combined_loss_and_journals_prediction(self):
        self.require('relative_pose_prior')
        view, model = camera(), CpuMap()
        prediction = torch.eye(4)
        result=prior.refine_prebirth_pose(view,model,lambda v: translated_render(v,model),
                    iterations=1,relative_prior_weight=1,relative_prediction=prediction)
        self.assertLess(result['rgbd_last'],result['rgbd_initial'])
        self.assertGreater(result['objective_last'],result['objective_initial'])
        self.assertEqual(result['objective_best'],result['objective_initial'])
        self.assertEqual(result['rgbd_best'],result['rgbd_initial'])
        self.assertEqual(result['relative_prior_best'],result['relative_prior_initial'])
        self.assertAlmostEqual(result['objective_last'],result['rgbd_last'] + result['relative_prior_last'],places=6)
        self.assertEqual(result['relative_prior_prediction'],prediction.tolist())
        self.assertEqual(result['settings']['relative_translation_sigma_m'],.005)
        self.assertEqual(result['settings']['relative_rotation_sigma_rad'],.005)
        torch.testing.assert_close(view.w2c,torch.eye(4),atol=0,rtol=0)

    def test_prior_does_not_mask_missing_native_render_gradients(self):
        self.require('relative_pose_prior')
        view, model = camera(), CpuMap()
        def renderer(_):
            return dict(render=torch.full((3,20,20),.49), depth=torch.ones(1,20,20),
                        opacity=torch.ones(1,20,20))
        result = prior.refine_prebirth_pose(view,model,renderer,iterations=15,
                    relative_prior_weight=1,relative_prediction=torch.eye(4))
        self.assertEqual(result['fallback'],'missing_camera_gradient')
        self.assertEqual(result['updates'],0)
        torch.testing.assert_close(view.w2c,torch.eye(4),atol=0,rtol=0)

    def test_enabled_first_node_preserves_existing_anchor_fallback(self):
        self.require('relative_pose_prior')
        view, model = camera(0), CpuMap()
        result = prior.refine_prebirth_pose(view,model,lambda _: self.fail('must not render'),
                    iterations=15,skip_reason='first_node_anchor',relative_prior_weight=1)
        self.assertEqual(result['fallback'],'first_node_anchor')
        self.assertEqual(result['render_calls'],0)
        torch.testing.assert_close(view.w2c,torch.eye(4),atol=0,rtol=0)

    def test_backend_uses_latest_existing_previous_pose_without_touching_it(self):
        self.require('relative_pose_prediction')
        backend=Flow4DBackend.__new__(Flow4DBackend)
        backend.device=torch.device('cpu')
        backend.options={'prebirth_pose_iterations':15,'prebirth_pose_relative_prior_weight':1}
        backend.config={'Training':{'lr':{'cam_rot_delta':.003,'cam_trans_delta':.001}}}
        backend.gaussians=CpuMap()
        old, latest, incoming=camera(1),camera(5),camera(7)
        latest.source_w2c[0,3]=.02
        latest.update_RT(torch.eye(3),torch.tensor([.025,0,0]))
        incoming.source_w2c[0,3]=.04
        backend.viewpoints={1:old,5:latest,8:camera(8)}
        values={}
        def capture(view,gs,renderer,**kwargs):
            values.update(kwargs)
            return {'status':'captured'}
        with tempfile.TemporaryDirectory() as directory:
            backend.output=Path(directory)
            with patch('src.flow_droid.mapping.flow4d_backend.refine_prebirth_pose',side_effect=capture):
                backend._prebirth_pose(incoming,first=False)
        self.assertEqual(values['relative_prior_weight'],1)
        self.assertFalse(values['relative_prediction'].requires_grad)
        torch.testing.assert_close(values['relative_prediction'],incoming.source_w2c @ torch.linalg.inv(latest.source_w2c) @ latest.w2c)
        self.assertAlmostEqual(float(latest.T[0]),.025,places=6)

    def test_backend_with_only_future_nodes_falls_back_without_using_them(self):
        backend=Flow4DBackend.__new__(Flow4DBackend)
        backend.device=torch.device('cpu')
        backend.options={'prebirth_pose_iterations':15,'prebirth_pose_relative_prior_weight':1}
        backend.config={'Training':{'lr':{'cam_rot_delta':.003,'cam_trans_delta':.001}}}
        backend.gaussians=CpuMap()
        backend.viewpoints={8:camera(8)}
        values={}
        def capture(view,gs,renderer,**kwargs):
            values.update(kwargs)
            return {'status':'captured'}
        with tempfile.TemporaryDirectory() as directory:
            backend.output=Path(directory)
            with patch('src.flow_droid.mapping.flow4d_backend.refine_prebirth_pose',side_effect=capture):
                backend._prebirth_pose(camera(7),first=False)
        self.assertEqual(values['skip_reason'],'no_previous_node')
        self.assertIsNone(values['relative_prediction'])

    def test_experiment_configs_differ_only_in_prebirth_options(self):
        suite=Path('configs/flow_droid/gmm_relative_pose_20261031')
        options=[]
        for name,iterations,weight in (('pose0',0,0),('pose15_legacy',15,0),('pose15_relative',15,1)):
            cfg=config.load_config(str(suite/f'{name}.yaml'))
            item=cfg['mapping']['flow4d']
            self.assertEqual(item['temporal_model'],'gmm')
            self.assertEqual(item['prebirth_pose_iterations'],iterations)
            self.assertEqual(item['prebirth_pose_relative_prior_weight'],weight)
            self.assertEqual(item['refine_iterations'],4500)
            self.assertEqual(item['refine_isotropic_weight'],0)
            self.assertFalse(item.get('pose_feedback',False))
            options.append({k:v for k,v in item.items() if k not in ('prebirth_pose_iterations','prebirth_pose_relative_prior_weight')})
        self.assertEqual(options[0],options[1])
        self.assertEqual(options[1],options[2])


if __name__ == '__main__':
    unittest.main()
