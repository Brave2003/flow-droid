from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from src.flow_droid.mapping.flow4d_mapper import Flow4DMapper


class OnlineMaskRevisionTests(unittest.TestCase):
    def make_mapper(self, source):
        initial = (torch.ones((2, 2), dtype=torch.bool) if source == 'none' else
                   torch.tensor([[True, False], [False, True]]) if source == 'yolo' else
                   torch.zeros((2, 2), dtype=torch.bool))
        camera = SimpleNamespace(depth=torch.ones((2, 2)), motion_mask=initial.clone())
        backend = SimpleNamespace(options={'mask_source': source}, nonrigid_evidence=False,
                                  viewpoints={7: camera}, revise_source_pose=lambda *args: None)
        mapper = Flow4DMapper.__new__(Flow4DMapper)
        mapper.backend = backend
        mapper.device = torch.device('cpu')
        mapper.video_idxs, mapper.frame_idxs, mapper.cameras = [0], [7], {}
        mapper.observation_stride = 0
        mapper._map_node = lambda *args, **kwargs: object()
        mapper._release_unused_cuda_cache = lambda: None
        return mapper, camera, initial

    def test_old_keyframe_retains_external_mask_after_tracker_update(self):
        for source in ('none', 'yolo'):
            with self.subTest(source=source):
                mapper, camera, initial = self.make_mapper(source)
                mapper._revise_observations = lambda snapshot: None
                snapshot = SimpleNamespace(poses=torch.zeros((2, 7)),
                                           uncertainties=torch.ones((2, 2, 2)),
                                           timestamps=[7, 8], available_frame=8)
                with patch('lietorch.SE3', side_effect=lambda pose: SimpleNamespace(matrix=lambda: torch.eye(4))):
                    mapper._map(1, snapshot)
                self.assertTrue(torch.equal(camera.motion_mask, initial))

    def test_old_keyframe_still_updates_native_uncertainty_mask(self):
        mapper, camera, _ = self.make_mapper(None)
        mapper._revise_observations = lambda snapshot: None
        snapshot = SimpleNamespace(poses=torch.zeros((2, 7)),
                                   uncertainties=torch.tensor([[[0.1, 0.9], [0.9, 0.1]],
                                                               [[0.1, 0.9], [0.9, 0.1]]]),
                                   timestamps=[7, 8], available_frame=8)
        with patch('lietorch.SE3', side_effect=lambda pose: SimpleNamespace(matrix=lambda: torch.eye(4))):
            mapper._map(1, snapshot)
        self.assertTrue(torch.equal(camera.motion_mask, torch.tensor([[True, False], [False, True]])))

    def test_intermediate_observation_retains_external_mask_on_pose_revision(self):
        for source in ('none', 'yolo'):
            with self.subTest(source=source):
                mapper, camera, initial = self.make_mapper(source)
                mapper.extra_observations = {7: {'left': 0, 'right': 1, 'base_c2w': torch.eye(4),
                    'original_left': torch.zeros(7), 'original_right': torch.zeros(7),
                    'weight': 0.5, 'flow': torch.zeros((2, 2, 2))}}
                snapshot = SimpleNamespace(poses=torch.zeros((2, 7)),
                                           uncertainties=torch.ones((2, 2, 2)), available_frame=8)
                with patch('src.flow_droid.mapping.delayed.revised_observation_pose', return_value=torch.eye(4)), \
                     patch('src.flow_droid.mapping.observations.warp_uncertainty', return_value=torch.ones((2, 2))):
                    mapper._revise_observations(snapshot)
                self.assertTrue(torch.equal(camera.motion_mask, initial))

    def test_final_ba_revision_retains_external_mask_on_intermediate_views(self):
        for source in ('none', 'yolo'):
            with self.subTest(source=source):
                mapper, camera, initial = self.make_mapper(source)
                mapper.video_idxs, mapper.frame_idxs = [], []
                mapper.video = SimpleNamespace(poses=torch.zeros((2, 7)),
                    uncertainties=torch.ones((2, 2, 2)), counter=SimpleNamespace(value=2),
                    get_lock=nullcontext)
                mapper.extra_observations = {7: {'left': 0, 'right': 1, 'base_c2w': torch.eye(4),
                    'original_left': torch.zeros(7), 'original_right': torch.zeros(7),
                    'weight': 0.5, 'flow': torch.zeros((2, 2, 2))}}
                with patch('src.flow_droid.mapping.delayed.revised_observation_pose', return_value=torch.eye(4)), \
                     patch('src.flow_droid.mapping.observations.warp_uncertainty', return_value=torch.ones((2, 2))):
                    mapper.sync_after_frontend_ba()
                self.assertTrue(torch.equal(camera.motion_mask, initial))


if __name__ == '__main__':
    unittest.main()
