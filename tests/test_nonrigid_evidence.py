import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.flow_droid.mapping.nonrigid_evidence import (classify_nonrigid, effective_static,
    initialize_camera_evidence, update_camera_uncertainty, refresh_camera_evidence, clear_camera_evidence)


def camera(tx=0.):
    return SimpleNamespace(R=torch.eye(3), T=torch.tensor([tx, 0., 0.]),
                           fx=10., fy=10., cx=0., cy=0.)


class NonrigidEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.d = torch.ones(7, 7)
        self.forward = torch.zeros(2, 7, 7)  # past -> current
        self.backward = torch.zeros(2, 7, 7)  # current -> past

    def classify(self, current=None, previous=None, current_camera=None, previous_camera=None):
        return classify_nonrigid(self.d if current is None else current,
                                 self.d if previous is None else previous,
                                 self.forward, self.backward,
                                 current_camera or camera(), previous_camera or camera())

    def test_static_and_camera_translation_remain_reliable_static(self):
        state = self.classify()
        self.assertEqual(state[3, 3].item(), 1)
        self.forward[0] = -1
        self.backward[0] = 1
        state = self.classify(previous_camera=camera(tx=.1))
        self.assertEqual(state[3, 3].item(), 1)

    def test_xy_and_axial_motion_promote(self):
        self.forward[0] = -2
        self.backward[0] = 2
        self.assertEqual(self.classify()[3, 3].item(), 2)
        self.forward.zero_()
        self.backward.zero_()
        self.assertEqual(self.classify(previous=self.d * 1.1)[3, 3].item(), 2)

    def test_invalid_depth_flow_and_detectable_boundary_are_unknown(self):
        previous = self.d.clone()
        previous[3, 3] = 0
        self.assertEqual(self.classify(previous=previous)[3, 3].item(), 0)
        previous = self.d.clone()
        previous[3, 4] = 1.2
        self.assertEqual(self.classify(previous=previous)[3, 3].item(), 0)
        self.forward[0] = 3
        self.assertEqual(self.classify()[3, 3].item(), 0)
        self.forward.zero_()
        self.backward[0, 3, 3] = float('nan')
        self.assertEqual(self.classify()[3, 3].item(), 0)

    def test_invalid_rigid_prediction_and_missing_support_are_unknown(self):
        self.assertEqual(self.classify(previous_camera=camera(tx=10.))[3, 3].item(), 0)
        self.assertEqual(self.classify()[6, 6].item(), 0)
        current = self.d.clone()
        current[4, 4] = float('nan')
        self.assertEqual(self.classify(current=current)[3, 3].item(), 0)

    def test_refresh_and_u_revision_keep_consistent_effective_mask(self):
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 2
        cur.depth, prev.depth = self.d.numpy().copy(), (self.d * 1.1).numpy().copy()
        u = torch.ones(7, 7, dtype=torch.bool)
        initialize_camera_evidence(cur, u)
        refresh_camera_evidence(cur, prev, (self.forward, self.backward), 12)
        self.assertFalse(cur.motion_mask[3, 3])
        self.assertEqual(cur.evidence_anchor, 2)
        self.assertEqual(cur.evidence_available_frame, 12)
        revised = u.clone()
        revised[2, 2] = False
        update_camera_uncertainty(cur, revised, 14)
        self.assertEqual(cur.u_available_frame, 14)
        self.assertFalse(cur.motion_mask[2, 2])
        self.assertFalse(cur.motion_mask[3, 3])
        refresh_camera_evidence(cur, prev, None, 13)
        self.assertTrue(cur.motion_mask[3, 3])
        self.assertFalse(cur.motion_mask[2, 2])
        self.assertEqual(cur.evidence_available_frame, 13)

    def test_future_anchor_and_unavailable_observation_are_rejected(self):
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 6
        cur.depth, prev.depth = self.d.numpy().copy(), self.d.numpy().copy()
        initialize_camera_evidence(cur, torch.ones(7, 7, dtype=torch.bool), 5)
        with self.assertRaisesRegex(ValueError, 'available'):
            refresh_camera_evidence(cur, prev, (self.forward, self.backward), 7)
        prev.uid = 2
        with self.assertRaisesRegex(ValueError, 'available'):
            refresh_camera_evidence(cur, prev, (self.forward, self.backward), 4)

    def test_backend_refresh_reads_cache_only_and_revises_with_available_pose(self):
        import json
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 2
        cur.depth, prev.depth = self.d.numpy().copy(), (self.d * 1.1).numpy().copy()
        initialize_camera_evidence(cur, torch.ones(7, 7, dtype=torch.bool), 9)
        initialize_camera_evidence(prev, torch.ones(7, 7, dtype=torch.bool), 8)
        with tempfile.TemporaryDirectory() as directory:
            class Fake:
                _refresh_nonrigid_evidence = Flow4DBackend._refresh_nonrigid_evidence
                refresh_revised_evidence = Flow4DBackend.refresh_revised_evidence
                def __init__(self):
                    self.output = Path(directory)
                    self.device = torch.device('cpu')
                    self.work_stats = None
                    self.flow_cache = {(5, 2): (self_forward, self_backward)}
                    self.viewpoints = {2: prev, 5: cur}
                def flow(self, *args):
                    raise AssertionError('must never call RAFT')
            self_forward, self_backward = self.forward, self.backward
            fake = Fake()
            fake._refresh_nonrigid_evidence(cur, prev, 9, 'birth')
            self.assertFalse(cur.motion_mask[3, 3])
            fake.refresh_revised_evidence(10)
            events = [json.loads(x) for x in (Path(directory) / 'evidence_events.jsonl').read_text().splitlines()]
            self.assertEqual(len(events), 1)
            fake.flow_cache.clear()
            fake.refresh_revised_evidence(11)  # no pose change
            self.assertTrue(cur.motion_mask[3, 3])
            self.assertEqual(cur.evidence_available_frame, 11)
            fake.flow_cache[(5, 2)] = (self_forward, self_backward)
            fake.refresh_revised_evidence(12)  # cache returns, still no pose change
            self.assertFalse(cur.motion_mask[3, 3])
            prev.T[0] = .01
            fake.refresh_revised_evidence(13)
            self.assertEqual(cur.evidence_available_frame, 13)
            events = [json.loads(x) for x in (Path(directory) / 'evidence_events.jsonl').read_text().splitlines()]
            self.assertEqual([x['extra_flow_calls'] for x in events], [0, 0, 0, 0])
            fake.flow_cache.clear()
            prev.T[0] = .02
            fake.refresh_revised_evidence(14)
            self.assertTrue(cur.motion_mask[3, 3])
            self.assertEqual(cur.evidence_available_frame, 14)

    def test_missing_anchor_clears_stale_evidence_and_preserves_u(self):
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 2
        cur.depth, prev.depth = self.d.numpy().copy(), (self.d * 1.1).numpy().copy()
        u = torch.ones(7, 7, dtype=torch.bool)
        u[2, 2] = False
        initialize_camera_evidence(cur, u)
        refresh_camera_evidence(cur, prev, (self.forward, self.backward), 12)
        self.assertFalse(cur.motion_mask[3, 3])
        clear_camera_evidence(cur, 13)
        self.assertTrue(cur.motion_mask[3, 3])
        self.assertFalse(cur.motion_mask[2, 2])
        self.assertEqual(cur.evidence_anchor, 2)
        self.assertIsNone(cur.evidence_anchor_pose)

    def test_checkpoint_cannot_toggle_mask_mechanism(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'model.pt'
            torch.save({'schema': 'flow4d-reference.v1', 'refinement_completed': False,
                        'options': {'nonrigid_evidence': False}}, source)
            with self.assertRaisesRegex(ValueError, 'evidence'):
                load_map(source, directory, 'cpu', overrides={'nonrigid_evidence': True})

    def test_effective_mask_only_promotes_nonrigid_and_never_demotes_u(self):
        u = torch.tensor([[True, True, True, False, False, False]])
        evidence = torch.tensor([[0, 1, 2, 0, 1, 2]])
        self.assertEqual(effective_static(u, evidence).tolist(), [[True, True, False, False, False, False]])
        self.assertEqual(u.tolist(), [[True, True, True, False, False, False]])

class TemporalMotionSupportTests(unittest.TestCase):
    def test_support_warps_current_to_previous_only_on_reliable_pixels(self):
        from src.flow_droid.mapping.nonrigid_evidence import temporal_motion_support
        prior = torch.zeros(4, 5, dtype=torch.bool)
        prior[1, 3] = True
        backward = torch.zeros(2, 4, 5)
        backward[0] = 1
        evidence = torch.ones(4, 5, dtype=torch.uint8)
        evidence[1, 1] = 0
        evidence[2, 2] = 2
        support = temporal_motion_support(evidence, prior, backward)
        self.assertTrue(support[1, 2])
        self.assertFalse(support[1, 3])
        self.assertFalse(support[1, 1])
        self.assertTrue(support[2, 2])
        self.assertFalse(support[0, 4])

    def test_refresh_u_revision_and_missing_flow(self):
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 2
        cur.depth = torch.ones(7, 7).numpy()
        prev.depth = (torch.ones(7, 7) * 1.1).numpy()
        u = torch.ones(7, 7, dtype=torch.bool)
        initialize_camera_evidence(prev, u, 2)
        initialize_camera_evidence(cur, u, 5)
        flow = torch.zeros(2, 7, 7)
        refresh_camera_evidence(cur, prev, (flow, flow), 5, temporal_motion=True)
        self.assertFalse(cur.motion_mask[3, 3])
        update_camera_uncertainty(cur, u, 7)
        self.assertFalse(cur.motion_mask[3, 3])
        refresh_camera_evidence(cur, prev, None, 8, temporal_motion=True)
        self.assertTrue(cur.motion_mask[3, 3])
        self.assertEqual(cur.evidence_available_frame, 8)

    def test_checkpoint_rejects_temporal_policy_change(self):
        from src.flow_droid.mapping.checkpoint import load_map
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'model.pt'
            torch.save({'schema': 'flow4d-reference.v1', 'refinement_completed': False,
                        'options': {'nonrigid_evidence': True}}, source)
            with self.assertRaisesRegex(ValueError, 'evidence'):
                load_map(source, directory, 'cpu', overrides={'temporal_motion_support': True})

    def test_pose_revision_rebuilds_dependent_support_and_roundtrips(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        first, middle, last = camera(), camera(), camera()
        for view, uid in ((first, 2), (middle, 5), (last, 8)):
            view.uid, view.depth = uid, torch.ones(7, 7).numpy()
            initialize_camera_evidence(view, torch.ones(7, 7, dtype=torch.bool), uid)
        f, b = torch.zeros(2, 7, 7), torch.zeros(2, 7, 7)
        f[0], b[0] = -2, 2
        z = torch.zeros(2, 7, 7)
        with tempfile.TemporaryDirectory() as directory:
            class Fake:
                _refresh_nonrigid_evidence = Flow4DBackend._refresh_nonrigid_evidence
                refresh_revised_evidence = Flow4DBackend.refresh_revised_evidence
                temporal_motion_support = True
                device = torch.device('cpu')
                work_stats = None
                output = Path(directory)
                viewpoints = {2: first, 5: middle, 8: last}
                flow_cache = {(5, 2): (f, b), (8, 5): (z, z)}
            backend = Fake()
            backend._refresh_nonrigid_evidence(middle, first, 8, 'birth')
            backend._refresh_nonrigid_evidence(last, middle, 8, 'birth')
            self.assertFalse(last.motion_mask[3, 3])
            path = Path(directory) / 'camera.pt'
            torch.save(vars(last), path)
            loaded = SimpleNamespace(**torch.load(path, weights_only=False))
            update_camera_uncertainty(loaded, torch.ones(7, 7, dtype=torch.bool), 9)
            self.assertFalse(loaded.motion_mask[3, 3])
            first.T[0] = .2
            backend.refresh_revised_evidence(10)
            self.assertTrue(middle.motion_mask[3, 3])
            self.assertTrue(last.motion_mask[3, 3])
            self.assertEqual(last.evidence_anchor_version, middle.evidence_version)
            self.assertEqual(last.evidence_available_frame, 10)

    def test_temporal_support_rejects_older_evidence_and_u_versions(self):
        cur, prev = camera(), camera()
        cur.uid, prev.uid = 5, 2
        cur.depth = prev.depth = torch.ones(7, 7).numpy()
        u = torch.ones(7, 7, dtype=torch.bool)
        initialize_camera_evidence(cur, u, 5)
        initialize_camera_evidence(prev, u, 2)
        flow = torch.zeros(2, 7, 7)
        refresh_camera_evidence(cur, prev, (flow, flow), 10, temporal_motion=True)
        with self.assertRaisesRegex(ValueError, 'older'):
            refresh_camera_evidence(cur, prev, (flow, flow), 9, temporal_motion=True)
        update_camera_uncertainty(cur, u, 12)
        with self.assertRaisesRegex(ValueError, 'older'):
            update_camera_uncertainty(cur, u, 11)


if __name__ == '__main__':
    unittest.main()
