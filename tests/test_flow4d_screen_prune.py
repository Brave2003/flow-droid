"""CPU regressions through real Gaussian densification, pruning and Adam state.

Only explicit CUDA allocation requests are redirected to CPU. Model methods,
random split sampling, temporal fields and optimizer operations remain real.
This verifies topology/state mechanics, not native rendering or map quality.
"""
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from src.flow_droid.mapping.reference.gaussian_model import GaussianModel


class _CpuAllocations(TorchFunctionMode):
    """Keep the model's allocation-only CUDA literals off the GPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        device = kwargs.get('device')
        if device is not None and torch.device(device).type == 'cuda':
            kwargs['device'] = torch.device('cpu')
        return func(*args, **kwargs)


_GLOBAL_FIELDS = {
    'xyz': '_xyz', 'f_dc': '_features_dc', 'f_rest': '_features_rest',
    'opacity': '_opacity', 'scaling': '_scaling', 'rotation': '_rotation',
}
_GMM_FIELDS = {
    'gmm_logits': '_gmm_logits', 'gmm_means': '_gmm_means',
    'gmm_scales': '_gmm_scales', 'gmm_amp': '_gmm_amp', 'tstart': '_tstart',
    'rot_logits': '_rot_logits', 'rot_quat': '_rot_quat',
}
_TEMPORAL_MODELS = ('gmm', 'fourier', 'fourier_faithful')


def _bindings(model):
    result = {name: getattr(model, field) for name, field in _GLOBAL_FIELDS.items()}
    result.update({f'delta_xyz_{i}': value for i, value in enumerate(model._delta_xyz)})
    if model.use_gmm:
        result.update({name: getattr(model, field) for name, field in _GMM_FIELDS.items()})
    if model.fourier is not None:
        result.update({f'fourier_{name}': value for name, value in model.fourier.fields.items()})
    return result


def _fixture(temporal_model, *, scales, radii, gradients, opacities=None):
    """Row IDs are lineage tags; rows 11, 12 and 13 are dynamic."""
    count = len(scales)
    config = {'model_params': {'temporal_model': 'gmm' if temporal_model == 'gmm' else 'fourier',
                              'use_gmm': temporal_model == 'gmm',
                              'use_gmm_rot': temporal_model == 'gmm', 'gmm_K': 2},
              'Training': {'window_size': 3}}
    if temporal_model == 'fourier_faithful':
        config['model_params'].update(fourier_profile='faithful', fourier_order=4,
                                      fourier_opacity_bias=2.)
    model = GaussianModel(1, config=config, init_deform='offset', nframes=20)
    model.kf_list = [2, 9]
    model.unique_kfIDs = torch.arange(10, 10 + count, dtype=torch.int32)
    model.n_obs = model.unique_kfIDs + 100
    model.dygs = torch.tensor([i in (11, 12, 13) for i in model.unique_kfIDs.tolist()])
    ids = model.unique_kfIDs.float()
    dynamic_ids = ids[model.dygs]
    dynamic_count = len(dynamic_ids)

    model._xyz = nn.Parameter(torch.stack((ids, ids * .1, ids * .01 + 2), dim=1))
    model._features_dc = nn.Parameter(ids[:, None, None].expand(-1, 1, 3).clone())
    model._features_rest = nn.Parameter(ids[:, None, None].expand(-1, 3, 3).clone() * .01)
    model._scaling = nn.Parameter(torch.tensor(scales)[:, None].expand(-1, 3).clone().log())
    model._rotation = nn.Parameter(torch.tensor([1., 0., 0., 0.]).repeat(count, 1))
    alpha = torch.tensor(opacities if opacities is not None else [.95] * count)
    model._opacity = nn.Parameter(torch.logit(alpha[:, None]))
    model._delta_xyz = nn.ParameterList([
        nn.Parameter(dynamic_ids[:, None].expand(-1, 3).clone() * .01 + time * .1)
        for time in range(2)
    ])
    if model.use_gmm:
        for i, field in enumerate(('_gmm_logits', '_gmm_means', '_gmm_scales', '_rot_logits')):
            setattr(model, field, nn.Parameter(dynamic_ids[:, None].repeat(1, 2) * .01 + i))
        model._gmm_amp = nn.Parameter(dynamic_ids * .02)
        model._tstart = nn.Parameter(dynamic_ids[:, None] * .001, requires_grad=False)
        quaternion = torch.tensor([1., .01, .02, .03]).repeat(dynamic_count, 2, 1)
        model._rot_quat = nn.Parameter(quaternion + dynamic_ids[:, None, None] * .001)
    else:
        values = model.fourier.new_values(dynamic_count, birth=0.)
        for name, value in values.items():
            shape = (dynamic_count,) + (1,) * (value.ndim - 1)
            values[name] = nn.Parameter(
                value + dynamic_ids.reshape(shape) * .001,
                requires_grad=name != 'fourier_birth')
        model.fourier.bind(values)

    model.spatial_lr_scale = 1.
    model.training_setup(SimpleNamespace(
        percent_dense=.01, position_lr_init=.01, feature_lr=.01, opacity_lr=.01,
        scaling_lr=.01, rotation_lr=.01, trbfs_lr=.01, position_lr_final=.001,
        position_lr_delay_mult=1., position_lr_max_steps=100))
    # A genuine Adam update creates nonzero, row-dependent moments. Zero LR
    # leaves the geometrical fixture exact while retaining the real state path.
    loss = torch.tensor(0.)
    for group in model.optimizer.param_groups:
        group['lr'] = 0.
        parameter = group['params'][0]
        if parameter.requires_grad:
            weights = torch.arange(1, parameter.numel() + 1, dtype=parameter.dtype).reshape(parameter.shape)
            loss = loss + (parameter * weights).sum()
    loss.backward()
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    model.max_radii2D = torch.tensor(radii, dtype=torch.float32)
    model.xyz_gradient_accum = torch.tensor(gradients, dtype=torch.float32)[:, None]
    model.denom = torch.ones(count, 1)
    snapshot = {'values': {name: value.detach().clone() for name, value in _bindings(model).items()},
                'state': {group['name']: {key: value.clone() for key, value in
                                         model.optimizer.state.get(group['params'][0], {}).items()}
                          for group in model.optimizer.param_groups}}
    return model, snapshot


class ScreenPruneTests(unittest.TestCase):
    def _assert_state_alignment(self, model, before, ids, source_rows, global_moments,
                                dynamic_rows, dynamic_moments):
        self.assertEqual(model.unique_kfIDs.tolist(), ids)
        self.assertEqual(model.n_obs.tolist(), [i + 100 for i in ids])
        self.assertEqual(model.dygs.tolist(), [i in (11, 12, 13) for i in ids])
        bindings = _bindings(model)
        self.assertEqual(set(bindings), {group['name'] for group in model.optimizer.param_groups})
        for group in model.optimizer.param_groups:
            name = group['name']
            parameter = group['params'][0]
            self.assertIs(parameter, bindings[name], name)
            self.assertEqual(parameter.device.type, 'cpu')
            self.assertTrue(bool(torch.isfinite(parameter).all()), name)
            global_field = name in _GLOBAL_FIELDS
            rows = source_rows if global_field else dynamic_rows
            moment_rows = global_moments if global_field else dynamic_moments
            self.assertEqual(len(parameter), len(rows), name)
            # Split changes xyz/scaling; every other row must follow its parent.
            if name not in ('xyz', 'scaling'):
                torch.testing.assert_close(parameter, before['values'][name][rows], rtol=0, atol=0)
            state_before = before['state'][name]
            state = model.optimizer.state.get(parameter, {})
            if state_before:
                self.assertEqual(int(state['step']), 1, name)
                for field in ('exp_avg', 'exp_avg_sq'):
                    expected = torch.zeros_like(parameter)
                    for target, original in enumerate(moment_rows):
                        if original is not None:
                            expected[target] = state_before[field][original]
                    torch.testing.assert_close(state[field], expected, rtol=0, atol=0)
            else:
                self.assertFalse(state, name)
        for statistic in (model.max_radii2D, model.xyz_gradient_accum, model.denom):
            self.assertEqual(len(statistic), len(ids))
            self.assertTrue(bool((statistic == 0).all()))

    def test_empty_densification_preserves_radius_until_screen_decision(self):
        for temporal in _TEMPORAL_MODELS:
            with self.subTest(temporal=temporal), _CpuAllocations():
                model, _ = _fixture(temporal, scales=[.005] * 3,
                                    radii=[30., 20., 2.], gradients=[0.] * 3)
                model.densify_and_prune(.5, .1, 1., 20.)
                self.assertEqual(model.unique_kfIDs.tolist(), [11, 12])

    def test_clone_inherits_rejection_but_moved_split_children_do_not(self):
        for temporal in _TEMPORAL_MODELS:
            with self.subTest(temporal=temporal), _CpuAllocations(), torch.random.fork_rng(devices=[]):
                model, before = _fixture(temporal,
                    scales=[.005, .005, .005, .08, .005, .08],
                    radii=[30., 30., 2., 30., 2., 30.], gradients=[0., 1., 1., 1., 0., 1.])
                torch.manual_seed(71)
                model.densify_and_prune(.5, .1, 1., 20.)
                # 10 dies, 11 and its identical clone die, 12 and its clone stay.
                # Dynamic 13 and static 15 split; repeated blocks must keep the
                # global rows distinct from the shorter dynamic temporal rows.
                self._assert_state_alignment(model, before, [12, 14, 12, 13, 15, 13, 15],
                    source_rows=[2, 4, 2, 3, 5, 3, 5],
                    global_moments=[2, 4, None, None, None, None, None],
                    dynamic_rows=[1, 1, 2, 2], dynamic_moments=[1, None, None, None])
                torch.testing.assert_close(model._xyz[:3], before['values']['xyz'][[2, 4, 2]])
                torch.testing.assert_close(model.get_scaling[-4:], torch.full((4, 3), .05))
                parents = before['values']['xyz'][[3, 5, 3, 5]]
                self.assertTrue(bool((model._xyz[-4:] != parents).any(dim=1).all()))

    def test_disabled_screen_gate_keeps_real_topology_and_adam_lifecycle(self):
        for temporal in _TEMPORAL_MODELS:
            for screen in (None, 0.):
                with self.subTest(temporal=temporal, screen=screen), _CpuAllocations():
                    model, before = _fixture(temporal,
                        scales=[.005, .005, .005, .08, .005, .08],
                        radii=[30., 30., 2., 30., 2., 30.], gradients=[0., 1., 1., 1., 0., 1.])
                    model.densify_and_prune(.5, .1, 1., screen)
                    self._assert_state_alignment(model, before, [10, 11, 12, 14, 11, 12, 13, 15, 13, 15],
                        source_rows=[0, 1, 2, 4, 1, 2, 3, 5, 3, 5],
                        global_moments=[0, 1, 2, 4, None, None, None, None, None, None],
                        dynamic_rows=[0, 1, 0, 1, 2, 2],
                        dynamic_moments=[0, 1, None, None, None, None])
                    xyz_before = model._xyz.detach().clone()
                    # Exercise a nonzero-LR Adam update after all real parameter
                    # replacement/filtering. Fixed birth metadata is excluded.
                    loss = torch.tensor(0.)
                    for group in model.optimizer.param_groups:
                        if group['name'] not in ('tstart', 'fourier_birth'):
                            group['lr'] = .001
                            loss = loss + group['params'][0].square().sum()
                    loss.backward()
                    model.optimizer.step()
                    self.assertFalse(torch.equal(model._xyz, xyz_before))
                    for group in model.optimizer.param_groups:
                        parameter = group['params'][0]
                        self.assertTrue(bool(torch.isfinite(parameter).all()), group['name'])
                        if group['name'] not in ('tstart', 'fourier_birth'):
                            self.assertEqual(int(model.optimizer.state[parameter]['step']), 2)

    def test_screen_boundary_and_independent_opacity_world_gates(self):
        for temporal in _TEMPORAL_MODELS:
            for screen, expected in ((20., [10, 14]), (None, [10, 11, 12, 14])):
                with self.subTest(temporal=temporal, screen=screen), _CpuAllocations():
                    model, _ = _fixture(temporal,
                        scales=[.005, .005, .2, .005, .005],
                        radii=[20., 20.1, 2., 2., 2.], gradients=[0.] * 5,
                        opacities=[.95, .95, .95, .05, .95])
                    model.densify_and_prune(.5, .1, 1., screen)
                    self.assertEqual(model.unique_kfIDs.tolist(), expected)


if __name__ == '__main__':
    unittest.main()
