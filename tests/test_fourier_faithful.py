"""CPU regressions for the optional source-style Fourier profile."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from src.flow_droid.mapping.temporal import FourierTemporal
from src.flow_droid.mapping import temporal


from fused_mapping_fixture import _mapping_fixture, _fake_render


def _faithful_checkpoint():
    model = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
    model.bind(model.new_values(1, 0.))
    return dict(schema='flow4d-reference.v1', refinement_completed=False, nframes=140,
                options=dict(temporal_model='fourier', fourier_order=4,
                             fourier_opacity_bias=2., fourier_profile='faithful'),
                config={'model_params': dict(temporal_model='fourier', fourier_profile='faithful',
                         fourier_order=4, fourier_opacity_bias=2., fourier_opacity_bias_lr=.01,
                         fourier_coefficient_lr=.001, fourier_birth_lr=.04),
                        'Training': dict(fourier_highfreq_loss=.001, temporal_opacity_loss=.001)},
                state={'dygs': torch.ones(1, dtype=torch.bool)},
                temporal_state={f'fourier_{k}': v.detach().clone() for k, v in model.fields.items()},
                optimizer={'param_groups': model.groups()})


class FourierFaithfulTests(unittest.TestCase):
    def test_faithful_rotation_is_normalized_right_product_with_static_rows_unchanged(self):
        model = FourierTemporal(4, 100, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, 0.))
        with torch.no_grad():
            model.fields['rotation_bias'][0, 0] = torch.pi / 2
        # A nonunit z-quarter-turn base followed by an x-quarter-turn residual.
        base = torch.tensor([[2. ** .5, 0., 0., 2. ** .5], [2., 0., 0., 0.]])
        result = model.rotation(base, torch.tensor([True, False]), 25)
        torch.testing.assert_close(result[0], torch.tensor([.5, .5, .5, .5]))
        self.assertTrue(torch.equal(result[1], base[1]))
        result[0, 1].backward()
        self.assertTrue(torch.isfinite(model.fields['rotation_bias'].grad).all())

    def test_faithful_opacity_uses_same_clamped_time_for_basis_and_birth(self):
        model = FourierTemporal(4, 100, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, 0.))
        base, dynamic = torch.ones(1, 1), torch.ones(1, dtype=torch.bool)
        torch.testing.assert_close(model.opacity(base, dynamic, -1), model.opacity(base, dynamic, 0))

    def test_birth_aware_regularization_and_actual_adam_update_preserve_static_rows(self):
        model = FourierTemporal(4, 100, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, .5))
        base = torch.tensor([[.5], [.7]], requires_grad=True)
        dynamic = torch.tensor([True, False])
        # The prior includes the birth discontinuity; it does not smooth logits alone.
        loss = model.regularization(base, dynamic, [0, 50], [0, 50])
        torch.testing.assert_close(loss, .001 * (.5 * torch.sigmoid(torch.tensor(2.))) ** 2)
        optimizer = torch.optim.Adam(model.groups())
        birth = model.fields['birth'].detach().clone()
        loss.backward()
        optimizer.step()
        self.assertLess(model.fields['opacity_bias'].item(), 2.)
        self.assertTrue(torch.equal(model.fields['birth'], birth))
        self.assertEqual(base.grad[1].item(), 0.)

    def test_faithful_birth_and_optimizer_match_source(self):
        model = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(2, 32 / 140))
        for key in ('opacity_cos', 'opacity_sin', 'rotation_cos', 'rotation_sin', 'rotation_bias'):
            self.assertTrue(torch.equal(model.fields[key], torch.zeros_like(model.fields[key])))
        torch.testing.assert_close(model.fields['opacity_bias'], torch.full((2,), 2.))
        rates = {group['name']: group['lr'] for group in model.groups()}
        self.assertEqual(rates['fourier_opacity_bias'], .01)
        self.assertEqual(rates['fourier_birth'], .04)
        for name in ('fourier_opacity_cos', 'fourier_opacity_sin', 'fourier_rotation_cos',
                     'fourier_rotation_sin', 'fourier_rotation_bias'):
            self.assertEqual(rates[name], .001)
        self.assertFalse(model.fields['birth'].requires_grad)
        base, dynamic = torch.ones(2, 1), torch.ones(2, dtype=torch.bool)
        self.assertTrue(torch.equal(model.opacity(base, dynamic, 31), torch.zeros_like(base)))
        torch.testing.assert_close(model.opacity(base, dynamic, 32), torch.sigmoid(torch.full_like(base, 2.)))
        torch.testing.assert_close(model.opacity(base, dynamic, 33), torch.sigmoid(torch.full_like(base, 2.)))

    def test_legacy_fourier_learning_rates_unchanged(self):
        model = FourierTemporal(2, 140, 'cpu')
        model.bind(model.new_values(1, 0.))
        self.assertEqual(model.fields['opacity_bias'].item(), 8.)
        self.assertTrue(all(group['lr'] == .001 for group in model.groups()))

    def test_regularizer_matches_source_formula_and_gradients(self):
        model = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, 0.))
        with torch.no_grad():
            model.fields['opacity_cos'][0] = torch.tensor([1., 2., 0., 0.])
            model.fields['rotation_cos'][0, 0, 0] = 1.
        self.assertTrue(hasattr(model, 'regularization'))
        base = torch.tensor([[.5], [.8]], requires_grad=True)
        dynamic = torch.tensor([True, False])
        loss = model.regularization(base, dynamic, [35, 999, 0], [0, 35])
        expected_hf = 17. / 4. + 1. / 12.
        expected_smooth = (.5 * (torch.sigmoid(torch.tensor(5.)) - .5)) ** 2
        torch.testing.assert_close(loss, .001 * (expected_hf + expected_smooth))
        loss.backward()
        self.assertGreater(float(model.fields['opacity_cos'].grad.abs().sum()), 0.)
        self.assertGreater(float(model.fields['rotation_cos'].grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(base.grad).all())
        self.assertEqual(base.grad[1].item(), 0.)

    def test_source_basis_and_rotation_at_quarter_period(self):
        model = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, 32 / 140))
        with torch.no_grad():
            model.fields['opacity_cos'][0, 1] = 1.
            model.fields['rotation_sin'][0, 0, 0] = torch.pi / 2
        dynamic = torch.ones(1, dtype=torch.bool)
        torch.testing.assert_close(model.opacity(torch.ones(1, 1), dynamic, 35),
                                   torch.sigmoid(torch.ones(1, 1)))
        root_half = 2. ** -.5
        expected = torch.tensor([[root_half, root_half, 0., 0.]])
        actual = model.rotation(torch.tensor([[1., 0., 0., 0.]]), dynamic, 35)
        torch.testing.assert_close(actual, expected)
        actual[:, 1].sum().backward()
        self.assertTrue(torch.isfinite(model.fields['rotation_sin'].grad).all())

    def test_regularizer_handles_one_node_and_empty_dynamic(self):
        model = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(1, 0.))
        with torch.no_grad():
            model.fields['opacity_sin'][0, 1] = 2.
        self.assertTrue(hasattr(model, 'regularization'))
        loss = model.regularization(torch.ones(1, 1), torch.ones(1, dtype=torch.bool), [0, 999], [0])
        torch.testing.assert_close(loss, torch.tensor(.004))
        empty = FourierTemporal(4, 140, 'cpu', opacity_bias=2., profile='faithful')
        empty.bind(empty.new_values(0, 0.))
        self.assertIsNone(empty.regularization(torch.ones(1, 1), torch.zeros(1, dtype=torch.bool), [0], [0]))
        legacy = FourierTemporal(2, 140, 'cpu')
        legacy.bind(legacy.new_values(1, 0.))
        self.assertIsNone(legacy.regularization(torch.ones(1, 1), torch.ones(1, dtype=torch.bool), [0], [0]))

    def test_profile_configuration_is_explicit_and_validated(self):
        self.assertTrue(hasattr(temporal, 'validate_fourier_profile'))
        validate = temporal.validate_fourier_profile
        self.assertEqual(validate({}), 'legacy')
        self.assertEqual(validate({'temporal_model': 'fourier', 'fourier_profile': 'faithful',
                                   'fourier_order': 4, 'fourier_opacity_bias': 2}), 'faithful')
        for options in ({'fourier_profile': 'unknown'},
                        {'fourier_profile': 'faithful'},
                        {'temporal_model': 'fourier', 'fourier_profile': 'faithful'},
                        {'temporal_model': 'fourier', 'fourier_profile': 'faithful',
                         'fourier_order': 4, 'fourier_opacity_bias': 8}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate(options)

    def test_invalid_profile_rejects_before_cuda_backend(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'faithful Fourier profile'):
                Flow4DBackend({'fourier_profile': 'faithful'}, 'cpu', directory, nframes=10)

    def test_effective_config_records_faithful_rates_and_weights(self):
        self.assertTrue(hasattr(temporal, 'apply_fourier_profile'))
        cfg = {'model_params': {}, 'Training': {}}
        options = {'temporal_model': 'fourier', 'fourier_profile': 'faithful',
                   'fourier_order': 4, 'fourier_opacity_bias': 2}
        temporal.apply_fourier_profile(options, cfg)
        self.assertFalse(cfg['model_params']['use_gmm'])
        self.assertFalse(cfg['model_params']['use_gmm_rot'])
        self.assertEqual(cfg['model_params']['fourier_profile'], 'faithful')
        self.assertEqual(cfg['model_params']['fourier_opacity_bias_lr'], .01)
        self.assertEqual(cfg['model_params']['fourier_coefficient_lr'], .001)
        self.assertEqual(cfg['model_params']['fourier_birth_lr'], .04)
        self.assertEqual(cfg['Training']['fourier_highfreq_loss'], .001)
        self.assertEqual(cfg['Training']['temporal_opacity_loss'], .001)
        untouched = {'model_params': {}, 'Training': {}}
        temporal.apply_fourier_profile({}, untouched)
        self.assertEqual(untouched, {'model_params': {}, 'Training': {}})

    def test_checkpoint_validates_temporal_topology_before_cuda_and_keeps_gmm_compatible(self):
        from src.flow_droid.mapping.checkpoint import _validate_fourier_checkpoint
        options = dict(temporal_model='fourier', fourier_profile='faithful',
                       fourier_order=4, fourier_opacity_bias=2.)
        config = {'model_params': dict(temporal_model='fourier', fourier_order=4, fourier_opacity_bias=2.),
                  'Training': {}}
        temporal.apply_fourier_profile(options, config)
        model = FourierTemporal(4, 100, 'cpu', opacity_bias=2., profile='faithful')
        model.bind(model.new_values(2, .1))
        saved = dict(nframes=100, config=config, state={'dygs': torch.tensor([True, False, True])},
                     temporal_state={f'fourier_{k}': v.detach().clone() for k, v in model.fields.items()},
                     optimizer={'param_groups': model.groups()})
        _validate_fourier_checkpoint(saved, options)
        for mutation in ('missing', 'row_count', 'capacity', 'nan', 'birth', 'gmm_state'):
            broken = copy.deepcopy(saved)
            if mutation == 'missing':
                del broken['temporal_state']['fourier_rotation_bias']
            elif mutation == 'row_count':
                broken['state']['dygs'] = torch.tensor([True, False, False])
            elif mutation == 'capacity':
                broken['temporal_state']['fourier_rotation_cos'] = torch.zeros(2, 2, 3)
            elif mutation == 'nan':
                broken['temporal_state']['fourier_opacity_cos'][0, 0] = float('nan')
            elif mutation == 'birth':
                broken['temporal_state']['fourier_birth'][0] = 1.1
            else:
                broken['state']['_gmm_amp'] = torch.zeros(2)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, 'Fourier checkpoint'):
                _validate_fourier_checkpoint(broken, options)
        # Explicit GMM archives do not need any Fourier fields/configuration.
        _validate_fourier_checkpoint({'temporal_state': None}, {'temporal_model': 'gmm'})

    def test_actual_adam_clone_and_prune_preserve_temporal_rows_moments_and_fixed_birth(self):
        from src.flow_droid.mapping.reference.gaussian_model import GaussianModel
        gs = GaussianModel.__new__(GaussianModel)
        gs.fourier = FourierTemporal(4, 100, 'cpu', opacity_bias=2., profile='faithful')
        gs.fourier.bind(gs.fourier.new_values(2, .2))
        gs.optimizer = torch.optim.Adam(gs.fourier.groups())
        loss = gs.fourier.opacity(torch.ones(2, 1), torch.ones(2, dtype=torch.bool), 50).sum()
        loss.backward()
        gs.optimizer.step()
        gs.optimizer.zero_grad(set_to_none=True)
        original = gs.fourier.fields['opacity_bias'].detach().clone()
        original_moment = gs.optimizer.state[gs.fourier.fields['opacity_bias']]['exp_avg'].clone()
        gs.fourier.bind(gs.cat_tensors_to_optimizer(gs.fourier.selected(torch.tensor([False, True]), 2)))
        torch.testing.assert_close(gs.fourier.fields['opacity_bias'], original[[0, 1, 1, 1]])
        torch.testing.assert_close(gs.optimizer.state[gs.fourier.fields['opacity_bias']]['exp_avg'],
                                   torch.cat((original_moment, torch.zeros(2))))
        gs.fourier.bind(gs._prune_optimizer(torch.ones(4, dtype=torch.bool),
                                            torch.tensor([True, False, True, False])))
        torch.testing.assert_close(gs.fourier.fields['opacity_bias'], original[[0, 1]])
        torch.testing.assert_close(gs.optimizer.state[gs.fourier.fields['opacity_bias']]['exp_avg'],
                                   torch.tensor([original_moment[0], 0.]))
        self.assertFalse(gs.fourier.fields['birth'].requires_grad)
        self.assertTrue(all(len(p) == 2 for p in gs.fourier.parameters()))

    def test_checkpoint_cannot_relabel_fourier_profile(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'map.pt'
            torch.save(dict(schema='flow4d-reference.v1', refinement_completed=False, nframes=140,
                            options=dict(temporal_model='fourier', fourier_order=4,
                                         fourier_opacity_bias=2, fourier_profile='faithful')), checkpoint)
            with self.assertRaisesRegex(ValueError, 'profile'):
                load_map(checkpoint, Path(directory)/'out', 'cpu', overrides={'fourier_profile': 'legacy'})

    def test_faithful_checkpoint_rejects_misleading_recorded_weights(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'map.pt'
            saved = _faithful_checkpoint()
            saved['config']['Training']['fourier_highfreq_loss'] = .002
            torch.save(saved, checkpoint)
            with self.assertRaisesRegex(ValueError, 'faithful Fourier checkpoint'):
                load_map(checkpoint, Path(directory)/'out', 'cpu')

    def test_faithful_checkpoint_rejects_different_saved_adam_rate(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'map.pt'
            saved = _faithful_checkpoint()
            for group in saved['optimizer']['param_groups']:
                if group['name'] == 'fourier_opacity_bias':
                    group['lr'] = .002
            torch.save(saved, checkpoint)
            with self.assertRaisesRegex(ValueError, 'faithful Fourier checkpoint'):
                load_map(checkpoint, Path(directory)/'out', 'cpu')

    def test_mapping_adds_regularizer_once_only_in_dynamic_stage_after_view_scaling(self):
        from src.flow_droid.mapping.reference import mapping
        mapper = _mapping_fixture()
        with mock.patch.object(mapping, 'render', _fake_render), \
             mock.patch.object(mapping, 'get_loss_mapping', lambda cfg, img, *a, **kw: img.sum() * 0):
            mapper.map([0, 2, 5], iters=2, dynamic_network='offset')
        self.assertEqual(mapper.gaussians.fourier.calls, [([0, 2, 5], [0, 2, 5, 7])])
        self.assertAlmostEqual(mapper.loss_history[0], 0., places=6)
        self.assertAlmostEqual(mapper.loss_history[1], .1, places=6)

    def test_refinement_regularizes_each_selected_set_once_after_view_scaling(self):
        from src.flow_droid.mapping.reference import mapping
        mapper = _mapping_fixture()
        with mock.patch.object(mapping, 'render', _fake_render):
            mapper.color_refinement(dynamic_network='offset')
        self.assertEqual(len(mapper.gaussians.fourier.calls), 2)
        for (loss, views), (nodes, known) in zip(mapper.refine_history, mapper.gaussians.fourier.calls):
            self.assertEqual(nodes, views)
            self.assertEqual(known, [0, 2, 5, 7])
            self.assertEqual(len(views), 2)
            self.assertAlmostEqual(loss, .1, places=6)

    def test_initialization_never_adds_fourier_regularizer(self):
        from src.flow_droid.mapping.reference import mapping
        mapper = _mapping_fixture()
        mapper.init_itr_num = 1
        mapper.init_gaussian_update = 10
        mapper.init_gaussian_reset = 100
        mapper.init_gaussian_th = .005
        mapper.init_gaussian_extent = 30.
        mapper.dystart = 0
        mapper.occ_aware_visibility = {}
        mapper.opt_params.densify_grad_threshold = .0002
        mapper.opt_params.densify_from_iter = 500
        with mock.patch.object(mapping, 'render', _fake_render), \
             mock.patch.object(mapping, 'get_loss_mapping', lambda cfg, img, *a, **kw: img.sum() * 0):
            mapper.initialize_map(0, mapper.viewpoints[0])
        self.assertEqual(mapper.gaussians.fourier.calls, [])

    def test_gmm_and_legacy_fourier_add_no_new_prior_in_actual_loops(self):
        from src.flow_droid.mapping.reference import mapping
        for legacy in (False, True):
            with self.subTest(legacy_fourier=legacy):
                mapper = _mapping_fixture(with_fourier=False)
                if legacy:
                    model = FourierTemporal(2, 140, 'cpu')
                    model.bind(model.new_values(1, 0.))
                    mapper.gaussians.fourier = model
                with mock.patch.object(mapping, 'render', _fake_render), \
                     mock.patch.object(mapping, 'get_loss_mapping', lambda cfg, img, *a, **kw: img.sum() * 0):
                    mapper.map([0, 2, 5], iters=2, dynamic_network='offset')
                    mapper.color_refinement(dynamic_network='offset')
                for loss in mapper.loss_history:
                    self.assertAlmostEqual(loss, 0., places=6)
                for loss, _ in mapper.refine_history:
                    self.assertAlmostEqual(loss, 0., places=6)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA Fourier lifecycle required')
class FourierFaithfulLifecycleTests(unittest.TestCase):
    def test_faithful_refinement_clone_checkpoint_and_adam(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera
        with tempfile.TemporaryDirectory() as directory:
            options = dict(init_iterations=2, iterations=2, refine_iterations=1,
                           temporal_model='fourier', fourier_profile='faithful',
                           fourier_order=4, fourier_opacity_bias=2., sampling_seed=43,
                           pcd_downsample_init=4, flow_loss=0., mask_loss=0.)
            backend = Flow4DBackend(options, 'cuda', directory, nframes=30,
                                    flow_estimator=lambda a, b: torch.zeros_like(a[:2]))
            depth = torch.ones(16, 16, device='cuda')
            uncertainty = depth * .1
            uncertainty[:, 8:] = .9
            backend.step(0, camera(), torch.ones(3, 16, 16, device='cuda') * .5, depth, uncertainty)
            gs = backend.gaussians
            self.assertGreater(int(gs.dygs.sum()), 0)
            self.assertEqual(gs.fourier.profile, 'faithful')
            self.assertEqual(next(g['lr'] for g in gs.optimizer.param_groups
                                  if g['name'] == 'fourier_opacity_bias'), .01)
            with torch.no_grad():
                gs.fourier.fields['opacity_cos'].fill_(.2)
            with mock.patch.object(gs.fourier, 'regularization', wraps=gs.fourier.regularization) as prior:
                backend.color_refinement(dynamic_network='offset')
            self.assertEqual(prior.call_count, 1)
            self.assertTrue(torch.isfinite(gs.fourier.fields['opacity_cos']).all())
            old = int(gs.dygs.sum())
            with torch.no_grad():
                gs._scaling.fill_(-6.)
                gs.densify_and_clone(torch.ones(len(gs.get_xyz), 1, device='cuda'), .01, 6.)
            self.assertEqual(int(gs.dygs.sum()), 2 * old)
            backend.save()
            restored = load_map(Path(directory)/'flow4d_map.pt', Path(directory)/'restored',
                                'cuda', trainable=True,
                                flow_estimator=lambda a, b: torch.zeros_like(a[:2]))
            self.assertEqual(restored.gaussians.fourier.profile, 'faithful')
            self.assertEqual(restored.config['Training']['fourier_highfreq_loss'], .001)
            self.assertEqual(restored.config['Training']['temporal_opacity_loss'], .001)
            self.assertEqual(next(g['lr'] for g in restored.gaussians.optimizer.param_groups
                                  if g['name'] == 'fourier_opacity_bias'), .01)
            for a, b in zip(gs.fourier.parameters(), restored.gaussians.fourier.parameters()):
                torch.testing.assert_close(a, b)
                for key, value in gs.optimizer.state.get(a, {}).items():
                    torch.testing.assert_close(value, restored.gaussians.optimizer.state[b][key])


if __name__ == '__main__':
    unittest.main()
