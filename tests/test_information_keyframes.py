import unittest
from types import SimpleNamespace

import torch


class InformationKeyframeTests(unittest.TestCase):
    def evidence(self, pixels, support=None):
        mask = torch.ones(32, 32, dtype=torch.bool) if support is None else support
        flow = torch.zeros(2, 32, 32)
        flow[0] = pixels
        return {'transform': torch.eye(4), 'support': mask,
                'static_reliability': mask.clone(),
                'conflict': torch.zeros_like(mask), 'rigid_flow': flow}

    def test_foreground_motion_does_not_force_stationary_camera_keyframe(self):
        from src.flow_droid.tracking.information_keyframes import keyframe_decision
        keep, record = keyframe_decision(20., 2.5, self.evidence(0.))
        self.assertFalse(keep)
        self.assertEqual(record['source'], 'static_geometry')

    def test_distributed_static_camera_motion_keeps_keyframe(self):
        from src.flow_droid.tracking.information_keyframes import keyframe_decision
        keep, record = keyframe_decision(.1, 2.5, self.evidence(24.))
        self.assertTrue(keep)
        self.assertAlmostEqual(record['motion'], 3.)

    def test_spatially_concentrated_support_preserves_legacy_decision(self):
        from src.flow_droid.tracking.information_keyframes import keyframe_decision
        support = torch.zeros(32, 32, dtype=torch.bool)
        support[:12, :12] = True
        keep, record = keyframe_decision(4., 2.5, self.evidence(0., support))
        self.assertTrue(keep)
        self.assertEqual(record['source'], 'legacy_fallback')

    def test_forced_frame_survives_no_motion_and_missing_geometry(self):
        from src.flow_droid.tracking.information_keyframes import keyframe_decision
        keep, record = keyframe_decision(0., 2.5, None, forced=True)
        self.assertTrue(keep)
        self.assertEqual(record['source'], 'forced')

    def test_nonfinite_rigid_motion_is_unknown(self):
        from src.flow_droid.tracking.information_keyframes import keyframe_decision
        evidence = self.evidence(float('nan'))
        keep, record = keyframe_decision(4., 2.5, evidence)
        self.assertTrue(keep)
        self.assertEqual(record['source'], 'legacy_fallback')

    def test_edge_ranking_prefers_distributed_support_and_preserves_inf(self):
        from src.flow_droid.tracking.information_keyframes import edge_information_scores
        distance = torch.tensor([4., 4., float('inf')])
        concentrated = torch.zeros(32, 32, dtype=torch.bool)
        concentrated[:8, :8] = True
        masks = {0: torch.ones_like(concentrated), 1: concentrated,
                 2: torch.ones_like(concentrated)}
        ranks = edge_information_scores(distance, torch.tensor([0, 1, 0]),
                                        torch.tensor([2, 2, 1]), masks)
        self.assertLess(float(ranks[0]), float(ranks[1]))
        self.assertTrue(torch.isinf(ranks[2]))
        torch.testing.assert_close(distance, torch.tensor([4., 4., float('inf')]))

    def test_unknown_edge_support_does_not_change_ranking(self):
        from src.flow_droid.tracking.information_keyframes import edge_information_scores
        distance = torch.tensor([1., 2., float('inf')])
        ranks = edge_information_scores(distance, torch.tensor([0, 1, 2]),
                                        torch.tensor([2, 2, 0]), {})
        torch.testing.assert_close(ranks, distance)

    def test_sensor_storage_is_actual_input_and_disabled_has_no_state(self):
        from src.flow_droid.tracking.localization_runtime import store_sensor_depth
        disabled = SimpleNamespace(cfg={'tracking': {}})
        store_sensor_depth(disabled, 3, torch.ones(4, 4), (4, 4))
        self.assertFalse(hasattr(disabled, 'localization_sensor_depths'))
        legacy = SimpleNamespace()
        store_sensor_depth(legacy, 3, torch.ones(4, 4), (4, 4))
        self.assertFalse(hasattr(legacy, 'localization_sensor_depths'))
        video = SimpleNamespace(cfg={'tracking': {
            'localization_experiments': {'bootstrap': True}}})
        measured = torch.ones(4, 4)
        measured[0, 0] = float('nan')
        store_sensor_depth(video, 3, measured, (8, 8))
        saved = video.localization_sensor_depths[3]
        self.assertEqual(tuple(saved.shape), (8, 8))
        self.assertEqual(float(saved[0, 0]), 0.)
        self.assertTrue(torch.isnan(measured[0, 0]))
        self.assertEqual(saved.device.type, 'cpu')

    def test_forced_frame_records_reliable_static_support_for_edge_selection(self):
        from src.flow_droid.tracking.localization_runtime import information_candidate
        video = SimpleNamespace(
            cfg={'tracking': {'localization_experiments': {
                'information_keyframes': True}}},
            counter=SimpleNamespace(value=1), timestamp=torch.tensor([4]),
            images=torch.zeros(1, 3, 32, 32), intrinsics=torch.ones(1, 4),
            down_scale=8,
            localization_sensor_depths={4: torch.ones(32, 32),
                                        13: torch.ones(32, 32)})
        evidence = self.evidence(0.)
        video._localization_geometry_frontend = SimpleNamespace(
            video=video, events=[], pair_evidence=lambda *args, **kwargs: evidence)
        keep = information_candidate(video, 13, torch.zeros(3, 32, 32),
                                     0., 2.5, forced=True)
        self.assertTrue(keep)
        self.assertEqual(video.localization_candidate_information['source'], 'forced')
        self.assertIn(4, getattr(video, 'localization_static_masks', {}))
        torch.testing.assert_close(video.localization_static_masks[4],
                                   evidence['support'])


if __name__ == '__main__':
    unittest.main()
