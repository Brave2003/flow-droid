"""CPU lifecycle checks; native rendering and accuracy require CUDA runs."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import random
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
from src.flow_droid.mapping.u2d_runtime import validate_config


class CpuBackend:
    """Replace the CUDA boundary while retaining real optimizer state and files."""
    def __init__(self, output, iterations=2):
        self.output = Path(output)
        self.options = dict(refine_iterations=iterations, isotropic_weight=1.,
                            refine_isotropic_weight=0., refine_seed=43,
                            refine_view_limit=0, geometry_depth='accumulated')
        self.refine_iterations = iterations
        self.isotropic_weight = 1.
        self.refinement_completed = False
        self.viewpoints = {0: torch.eye(4), 2: torch.eye(4), 5: torch.eye(4)}
        self.parameter = torch.nn.Parameter(torch.tensor(1.))
        self.optimizer = torch.optim.Adam([self.parameter], lr=.01)
        self.parameter.square().backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.source_commit, self.source_hashes = 'cpu-fixture', {}
        self.calls, self.selected = [], []

    def save(self, name='flow4d_map.pt'):
        self.calls.append(('save', name))
        (self.output / name).write_text(json.dumps(dict(
            options=self.options, isotropic_weight=self.isotropic_weight,
            refinement_completed=self.refinement_completed)))

    def evaluate(self, tag, **kwargs):
        self.calls.append(('evaluate', tag))
        (self.output / (tag + '.json')).write_text('{}')

    def color_refinement(self, dynamic_network=False):
        if dynamic_network != 'offset':
            raise AssertionError('must retain dynamic offset refinement')
        self.calls.append(('refine', self.refine_iterations))
        for _ in range(self.refine_iterations):
            pool = list(getattr(self, 'refinement_view_ids', self.viewpoints))
            chosen = [pool.pop(random.randint(0, len(pool) - 1))
                      for _ in range(min(10, len(pool)))]
            self.selected.append(chosen)
            self.parameter.square().backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.refinement_completed = True


def make_mapper(directory, iterations=2):
    mapper = Flow4DMapper.__new__(Flow4DMapper)
    mapper.backend = CpuBackend(directory, iterations)
    mapper.config = {'setup_seed': 43, 'mapping': {'enable': True,
        'backend': 'flow4d', 'flow4d': mapper.backend.options,
        'final_refine_iters': 3000, 'eval_before_final_ba': False},
        'tracking': {'backend': {'final_ba': False}}, 'fast_mode': True}
    mapper.device = 'cpu'
    mapper.reader = SimpleNamespace(poses='evaluation only')
    mapper.defer_refinement = False
    mapper.observation_stride = 0
    mapper.pose_feedback = False
    mapper.observation_journal = None
    mapper.frame_idxs, mapper.video_idxs = [], []
    mapper.extra_observations = {}
    return mapper


class FinalRefineTests(unittest.TestCase):
    def test_online_end_drains_pending_nodes_and_saves_before_without_refining(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory)
            messages = iter([
                dict(end=False, just_initialized=True, video_idx=0),
                dict(end=False, just_initialized=False, video_idx=1),
                dict(end=True, just_initialized=False)])
            mapper.pipe = SimpleNamespace(recv=lambda: next(messages), send=lambda _: None)
            mapped = []
            mapper._map = lambda index, snapshot: mapped.append(index)
            original_save = mapper.backend.save
            def save(name='flow4d_map.pt'):
                self.assertEqual(mapped, [0, 1])
                original_save(name)
            mapper.backend.save = save
            with patch('torch.cuda.device', return_value=nullcontext()):
                mapper._run()
            before = json.loads(Path(directory, 'before_refine.pt').read_text())
            self.assertFalse(before['refinement_completed'])
            self.assertEqual(before['isotropic_weight'], 1.)
            self.assertFalse(any(call[0] == 'refine' for call in mapper.backend.calls))

    def test_final_phase_preserves_adam_nodes_and_before_then_runs_once(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory)
            backend = mapper.backend
            backend.save('before_refine.pt')
            before = Path(directory, 'before_refine.pt').read_bytes()
            optimizer = backend.optimizer
            cameras = copy.deepcopy(backend.viewpoints)
            random.seed(999)
            mapper.final_refine()
            self.assertIs(backend.optimizer, optimizer)
            self.assertEqual(int(optimizer.state[backend.parameter]['step']), 3)
            self.assertEqual(backend.isotropic_weight, 0.)
            self.assertEqual(backend.options['isotropic_weight'], 0.)
            self.assertEqual(backend.selected[0], [0, 5, 2])
            self.assertTrue(all(set(row) == {0, 2, 5} for row in backend.selected))
            for frame, pose in cameras.items():
                torch.testing.assert_close(backend.viewpoints[frame], pose)
            self.assertEqual(Path(directory, 'before_refine.pt').read_bytes(), before)
            report = json.loads(Path(directory, 'final_refine_manifest.json').read_text())
            self.assertEqual(report['iterations'], 2)
            self.assertEqual(report['training_frame_ids'], [0, 2, 5])
            self.assertEqual(report['online_options']['isotropic_weight'], 1.)
            self.assertEqual(report['effective_options']['isotropic_weight'], 0.)
            self.assertEqual(report['seed'], 43)
            self.assertEqual(report['status'], 'complete')
            calls = list(backend.calls)
            mapper.final_refine()
            self.assertEqual(backend.calls, calls)

    def test_zero_budget_skips_and_failure_has_no_success_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory, iterations=0)
            mapper.final_refine()
            self.assertEqual(mapper.backend.calls, [])
            mapper.backend.refine_iterations = 2
            mapper.backend.options['refine_iterations'] = 2
            def fail(**kwargs):
                raise RuntimeError('injected native refinement failure')
            mapper.backend.color_refinement = fail
            with self.assertRaisesRegex(RuntimeError, 'native refinement failure'):
                mapper.final_refine()
            self.assertFalse(mapper.backend.refinement_completed)
            self.assertFalse(Path(directory, 'flow4d_map.pt').exists())
            self.assertFalse(Path(directory, 'after_refine.json').exists())
            self.assertFalse(Path(directory, 'final_refine_manifest.json').exists())

    def test_defer_alone_does_not_rebase_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory)
            mapper.defer_refinement = True
            def unexpected_sync():
                self.fail('defer alone must not resynchronize map cameras')
            mapper.sync_after_frontend_ba = unexpected_sync
            mapper.final_refine()

    def test_save_evaluate_or_manifest_failure_cannot_silently_complete_on_retry(self):
        for stage in ('save', 'evaluate', 'manifest'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                mapper = make_mapper(directory)
                backend = mapper.backend
                original_write = Path.write_text
                def write(path, *args, **kwargs):
                    if stage == 'manifest' and path.name == 'final_refine_manifest.json.tmp':
                        raise OSError('injected manifest failure')
                    return original_write(path, *args, **kwargs)
                def fail(*args, **kwargs):
                    raise OSError('injected stage output failure')
                if stage in ('save', 'evaluate'):
                    setattr(backend, stage, fail)
                with patch.object(Path, 'write_text', write):
                    with self.assertRaises(OSError):
                        mapper.final_refine()
                self.assertTrue(backend.refinement_completed)
                self.assertFalse(Path(directory, 'final_refine_manifest.json').exists())
                updates = len(backend.selected)
                with self.assertRaisesRegex(RuntimeError, 'failed'):
                    mapper.final_refine()
                self.assertEqual(len(backend.selected), updates)

    def test_terminate_automatically_uses_flow4d_budget(self):
        from src.slam import SLAM
        from src.utils.datasets import RGB_NoPose
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory)
            mapper.gaussians = SimpleNamespace(save_ply=lambda _: None)
            slam = SLAM.__new__(SLAM)
            slam.cfg, slam.mapper, slam.save_dir = mapper.config, mapper, directory
            slam.stream = RGB_NoPose.__new__(RGB_NoPose)
            slam.video = SimpleNamespace(save_video=lambda _: None)
            slam.traj_filler = SimpleNamespace(setup_feature_extractor=lambda: None)
            slam.printer = SimpleNamespace(print=lambda *args: None)
            slam.logger = None
            with patch('src.slam.full_traj_fill', return_value=[]), \
                 patch('src.slam.full_traj_eval'), \
                 patch('src.slam.timer._report_summary'), \
                 patch('src.flow_droid.evaluation.run_report.evaluate_droid_run', return_value={}), \
                 patch('src.flow_droid.evaluation.run_report.reconstruction_reports', return_value={}):
                slam.terminate()
            self.assertTrue(slam.final_clean)
            self.assertEqual(mapper.backend.refine_iterations, 2)
            self.assertEqual([c for c in mapper.backend.calls if c[0] == 'refine'], [('refine', 2)])
            self.assertTrue(Path(directory, 'final_refine_manifest.json').is_file())

    def test_fast_mode_preserves_explicit_flow4d_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory, iterations=4500)
            cfg = mapper.config
            weights = Path(directory, 'raft.pth')
            weights.touch()
            cfg['mapping']['flow4d']['raft_weights'] = str(weights)
            cfg['mapping']['final_refine_iters'] = 4500
            cfg['tracking']['uncertainty_params'] = dict(activate=True, enable_affine_transform=True)
            cfg.update(scene='cpu', dataset='fixture', data=dict(output=directory))
            config_path = Path(directory, 'input.yaml')
            config_path.write_text(yaml.safe_dump(cfg))
            captured = []
            class NoGpuSlam:
                def __init__(self, config, dataset):
                    captured.append(config)
                def run(self):
                    pass
            with patch.object(sys, 'argv', ['run.py', '--config', str(config_path)]), \
                 patch('src.slam.SLAM', NoGpuSlam), \
                 patch('src.utils.datasets.get_dataset', return_value=None), \
                 patch('torch.multiprocessing.set_start_method'):
                runpy.run_path('run.py', run_name='__main__')
            saved = yaml.safe_load(Path(directory, 'cpu/cfg.yaml').read_text())
            self.assertEqual(saved['mapping']['final_refine_iters'], 4500)
            self.assertEqual(saved['mapping']['flow4d']['refine_iterations'], 4500)

    def test_invalid_final_stage_options_fail_before_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = make_mapper(directory)
            cfg = mapper.config
            weights = Path(directory, 'raft.pth')
            weights.touch()
            cfg['mapping']['flow4d']['raft_weights'] = str(weights)
            cfg['tracking']['uncertainty_params'] = dict(activate=True, enable_affine_transform=True)
            invalid = [('refine_iterations', -1), ('refine_iterations', 1.5),
                       ('refine_isotropic_weight', float('nan')),
                       ('refine_isotropic_weight', -.1), ('refine_seed', -1),
                       ('refine_seed', 1.5), ('refine_view_limit', 1.5)]
            for name, value in invalid:
                with self.subTest(name=name, value=value):
                    candidate = copy.deepcopy(cfg)
                    candidate['mapping']['flow4d'][name] = value
                    with self.assertRaises(ValueError):
                        validate_config(candidate)
