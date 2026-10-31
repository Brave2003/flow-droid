"""CPU sampling regressions through the real final/refinement control paths.

Only rendering, image losses and persistence/evaluation boundaries are replaced.
This does not verify native CUDA rendering or historical numerical equivalence.
"""
from contextlib import nullcontext
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper
from src.flow_droid.mapping.reference import mapping
from tests.fused_mapping_fixture import _fake_render, _mapping_fixture


# Deliberately unsorted: sorting, reversing or truncating the saved node pool
# changes the expected sequence. Odd node IDs represent additional observations.
TRAINING_IDS = (20, 0, 4, 2, 18, 1, 9, 7, 14, 3, 16, 5, 12, 6, 11, 8, 10)
EXPECTED_SEED43 = (
    [0, 16, 6, 8, 2, 3, 7, 4, 11, 10],
    [20, 11, 16, 9, 12, 5, 14, 3, 2, 0],
)


class FinalRefineSamplingTests(unittest.TestCase):
    def _run_real_refinement(self, training_ids, initial_seed):
        fixture = _mapping_fixture(with_fourier=False)
        backend = Flow4DBackend.__new__(Flow4DBackend)
        backend.__dict__.update(vars(fixture))
        backend.device = torch.device('cpu')
        backend.work_stats = None
        backend.refinement_completed = False
        backend.refine_exposure = False
        backend.isotropic_weight = 1.
        backend.source_commit, backend.source_hashes = 'cpu-sampling-fixture', {}
        backend.options.update(refine_iterations=2, refine_view_limit=0,
                               refine_isotropic_weight=0., refine_seed=43)
        backend.gaussians.kf_list = list(training_ids)
        backend.viewpoints = {
            frame: SimpleNamespace(
                uid=frame, original_image=torch.zeros(3, 2, 2),
                depth=torch.zeros(2, 2).numpy(),
                motion_mask=torch.ones(2, 2, dtype=torch.bool),
                observation_kind='additional' if frame % 2 else 'keyframe')
            for frame in training_ids
        }
        # Carry nonzero Adam state into the actual refinement loop.
        parameter = backend.gaussians.value
        optimizer = torch.optim.Adam([parameter], lr=.01)
        backend.gaussians.optimizer = optimizer
        parameter.square().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        value_before = parameter.detach().clone()
        self.assertGreater(float(optimizer.state[parameter]['exp_avg'].abs()), 0.)

        rendered = []

        def render(camera, gaussians, *args, **kwargs):
            rendered.append(camera.uid)
            package = _fake_render(camera, gaussians, *args, **kwargs)
            package['render'] = package['render'] + gaussians.value
            return package

        def image_l1(image, target, **kwargs):
            return (image - target).abs().mean()

        def image_ssim(image, target, **kwargs):
            return image.sum() * 0 + 1.

        with tempfile.TemporaryDirectory() as directory:
            backend.output = Path(directory)
            backend.save = mock.Mock()
            backend.evaluate = mock.Mock()
            mapper = Flow4DMapper.__new__(Flow4DMapper)
            mapper.backend = backend
            mapper.config = {'setup_seed': 43,
                             'tracking': {'backend': {'final_ba': False}}}
            mapper.reader = SimpleNamespace(poses='evaluation only')
            mapper.defer_refinement = False
            mapper.sync_after_frontend_ba = mock.Mock()
            random.seed(initial_seed)
            with mock.patch('torch.cuda.device', return_value=nullcontext()), \
                 mock.patch.object(mapping, 'render', side_effect=render), \
                 mock.patch.object(mapping, 'l1_loss', side_effect=image_l1), \
                 mock.patch.object(mapping, 'ssim', side_effect=image_ssim):
                mapper.final_refine()

            mapper.sync_after_frontend_ba.assert_not_called()
            backend.save.assert_called_once_with()
            backend.evaluate.assert_called_once_with(
                'after_refine', ground_truth=mapper.reader.poses)

        self.assertIs(backend.gaussians.optimizer, optimizer)
        self.assertEqual(int(optimizer.state[parameter]['step']), 3)
        self.assertLess(float(parameter.detach()), float(value_before))
        self.assertTrue(backend.refinement_completed)
        self.assertEqual(list(backend.viewpoints), list(training_ids))
        self.assertEqual(backend.gaussians.kf_list, list(training_ids))
        return [views for _, views in backend.refine_history], rendered

    def test_stage_seed_samples_all_saved_nodes_in_insertion_order(self):
        # Seed43 pop indices, computed independently once, are:
        # step1: 1,9,11,12,2,7,5,1,7,7; step2: 0,13,9,5,9,8,6,6,2,0.
        # Literal expected node IDs prevent using the sampler under test as oracle.
        selected, rendered = self._run_real_refinement(TRAINING_IDS, initial_seed=999)
        self.assertEqual(selected, list(EXPECTED_SEED43))
        self.assertEqual(rendered, [frame for row in EXPECTED_SEED43 for frame in row])
        additional = {frame for frame in TRAINING_IDS if frame % 2}
        for row in selected:
            self.assertEqual(len(row), 10)
            self.assertEqual(len(set(row)), 10)
            self.assertTrue(set(row) <= set(TRAINING_IDS))
            self.assertTrue(set(row) & additional)
            self.assertTrue(set(row) & set(TRAINING_IDS[10:]))
        # A second complete draw of ten and repeated nodes prove pool rebuilding.
        self.assertTrue(set(selected[0]) & set(selected[1]))
        self.assertIn(20, selected[1])

    def test_fewer_than_ten_saved_nodes_are_all_sampled_each_step(self):
        training_ids = (8, 1, 4, 3)
        selected, rendered = self._run_real_refinement(training_ids, initial_seed=321)
        self.assertEqual(len(selected), 2)
        for row in selected:
            self.assertEqual(len(row), len(training_ids))
            self.assertEqual(set(row), set(training_ids))
        self.assertEqual(rendered, [frame for row in selected for frame in row])


if __name__ == '__main__':
    unittest.main()
