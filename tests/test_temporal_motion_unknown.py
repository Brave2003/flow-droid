import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.flow_droid.mapping.nonrigid_evidence import initialize_camera_evidence, refresh_camera_evidence
from src.flow_droid.mapping.flow4d_backend import Flow4DBackend, known_uncertainty_mask, static_motion_mask
from src.flow_droid.mapping.observations import warp_uncertainty
from src.flow_droid.mapping.reference.mapping_loss import get_loss_mapping_rgbd, motion_bce


def camera(uid, uncertainty):
    obj = SimpleNamespace(uid=uid, depth=np.ones((3, 3), dtype=np.float32), R=torch.eye(3),
                          T=torch.zeros(3), fx=10., fy=10., cx=0., cy=0.)
    initialize_camera_evidence(obj, static_motion_mask(uncertainty, (3, 3)), uid)
    obj.u_known_mask = known_uncertainty_mask(uncertainty, (3, 3))
    obj.temporal_motion = True
    return obj


class TemporalUnknownTests(unittest.TestCase):
    def test_dense_flow_invalid_samples_cannot_poison_loss_or_gradients(self):
        from src.flow_droid.mapping.nonrigid_evidence import motion_dynamic
        from src.flow_droid.mapping.reference.loss_utils import prepare_dense_flow, l1_loss, gradient_loss_flow
        u = torch.ones(3, 3)
        u[0, 0] = float('nan')
        view = camera(1, u)
        mask = motion_dynamic(view).unsqueeze(-1).expand(-1, -1, 2)
        flow = torch.arange(18, dtype=torch.float32).reshape(3, 3, 2) / 10
        flow[0, 0, 0], flow[1, 1, 1] = float('nan'), float('inf')
        safe_flow, valid_mask = prepare_dense_flow(flow, mask, enabled=True)
        prediction = torch.ones(3, 3, 2, requires_grad=True)
        loss = l1_loss(safe_flow * valid_mask, prediction * valid_mask)
        loss = loss + gradient_loss_flow(safe_flow, prediction, mask=valid_mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(float(prediction.grad[0, 0].abs().sum()), 0.)
        self.assertEqual(float(prediction.grad[1, 1].abs().sum()), 0.)
        expected = mask.clone()
        expected[1, 1] = False
        self.assertTrue(torch.equal(valid_mask, expected))
        self.assertTrue(torch.equal(safe_flow[expected], flow[expected]))
        reference_flow = torch.nan_to_num(flow, nan=0., posinf=0., neginf=0.)
        reference_prediction = torch.ones(3, 3, 2, requires_grad=True)
        reference_loss = l1_loss(reference_flow * expected, reference_prediction * expected)
        reference_loss += gradient_loss_flow(reference_flow, reference_prediction, mask=expected)
        reference_loss.backward()
        self.assertTrue(torch.equal(loss, reference_loss))
        self.assertTrue(torch.equal(prediction.grad, reference_prediction.grad))
        off_flow, off_mask = prepare_dense_flow(flow, mask, enabled=False)
        self.assertIs(off_flow, flow)
        self.assertIs(off_mask, mask)

    def test_unknown_u_and_absent_or_invalid_flow_produce_no_label(self):
        from src.flow_droid.mapping.nonrigid_evidence import motion_static, motion_dynamic
        u = torch.tensor([[float('nan'), float('inf'), 0.], [0., 1., 0.], [0., 0., 0.]])
        prev, cur = camera(1, torch.zeros(3, 3)), camera(2, u)
        invalid = torch.full((2, 3, 3), float('nan'))
        for pair in (None, (invalid, invalid)):
            refresh_camera_evidence(cur, prev, pair, 2, temporal_motion=True)
            self.assertFalse(motion_static(cur)[0, :2].any())
            self.assertFalse(motion_dynamic(cur)[0, :2].any())
            self.assertTrue(motion_dynamic(cur)[1, 1])
            self.assertTrue(motion_static(cur)[0, 2])
        baseline = SimpleNamespace(motion_mask=torch.tensor([[True, False]]))
        self.assertEqual(motion_dynamic(baseline).tolist(), [[False, True]])
        self.assertEqual(motion_static(baseline).tolist(), [[True, False]])

    def test_warped_u_is_unknown_outside_and_at_nonfinite_samples(self):
        u = torch.zeros(3, 3)
        u[1, 1] = float('nan')
        flow = torch.zeros(2, 3, 3)
        flow[0, 0, 0] = -1
        flow[0, 2, 2] = float('inf')
        warped = warp_uncertainty(u, flow, preserve_unknown=True)
        self.assertFalse(torch.isfinite(warped[0, 0]))
        self.assertFalse(torch.isfinite(warped[1, 1]))
        self.assertFalse(torch.isfinite(warped[2, 2]))

    def test_full_rgbd_loss_keeps_unknown_without_dynamic_upweight(self):
        u = torch.zeros(3, 3)
        u[1, 1] = float('nan')
        view = camera(1, u)
        view.original_image = torch.zeros(3, 3, 3)
        image = torch.ones(3, 3, 3)
        depth = torch.ones(1, 3, 3)
        config = {'Training': {'alpha': 1., 'rgb_boundary_threshold': -1.}}
        loss = get_loss_mapping_rgbd(config, image, depth, view, dynamic=True)
        self.assertAlmostEqual(float(loss), 1.)

    def test_pose_window_combination_rejected_before_cuda(self):
        with self.assertRaisesRegex(ValueError, 'geometric_pose_window'):
            Flow4DBackend({'nonrigid_evidence': True, 'temporal_motion_support': True,
                           'geometric_pose_window': 2}, 'cpu', '/tmp', nframes=2)

    def test_birth_depth_excludes_unknown_but_keeps_valid_depth(self):
        u = torch.zeros(3, 3)
        u[1, 1] = float('nan')
        view = camera(1, u)
        view.original_image = torch.zeros(3, 3, 3)
        class FakeGaussians:
            def create_pcd_from_image(self, birth_camera, init, depthmap, new_mask):
                self.depth = depthmap.copy()
                return (torch.empty(0, 3),)
        fake = SimpleNamespace(gaussians=FakeGaussians(), device=torch.device('cpu'))
        self.assertEqual(Flow4DBackend._insert(fake, view, True), 0)
        self.assertEqual(fake.gaussians.depth[1, 1], 0.)
        self.assertEqual(fake.gaussians.depth[0, 0], 1.)

    def test_alpha_supervision_excludes_unknown_gradient(self):
        u = torch.zeros(3, 3)
        u[1, 1] = float('inf')
        view = camera(1, u)
        prediction = torch.full((1, 3, 3), .5, requires_grad=True)
        motion_bce(prediction, view).backward()
        self.assertEqual(float(prediction.grad[0, 1, 1]), 0.)
        self.assertGreater(float(prediction.grad[0, 0, 0]), 0.)

    def test_uncertainty_revision_updates_validity_and_flow_mask(self):
        from src.flow_droid.mapping.nonrigid_evidence import motion_dynamic, motion_static
        cur = camera(2, torch.zeros(3, 3))
        fake = SimpleNamespace(viewpoints={2: cur}, bidirectional_score=False,
                               temporal_motion_support=True, options={})
        u = torch.ones(3, 3)
        u[0, 0], u[1, 1] = float('inf'), float('nan')
        Flow4DBackend.update_evidence_uncertainty(fake, 2, u, 4)
        self.assertFalse(motion_static(cur)[0, 0])
        self.assertFalse(motion_dynamic(cur)[0, 0])
        self.assertFalse(motion_dynamic(cur)[1, 1])
        self.assertTrue(motion_dynamic(cur)[2, 2])
        with self.assertRaisesRegex(ValueError, 'older'):
            Flow4DBackend.update_evidence_uncertainty(fake, 2, torch.zeros(3, 3), 3)
        self.assertFalse(cur.u_known_mask[0, 0])

    def test_invalid_flow_cannot_authorize_dynamic_insertion(self):
        from src.flow_droid.mapping.reference.mapping import ReferenceMapping
        view, previous = camera(2, torch.ones(3, 3)), camera(1, torch.zeros(3, 3))
        for v in (view, previous):
            v.original_image = torch.zeros(3, 3, 3)
        view.nonrigid_evidence.zero_()
        fake = SimpleNamespace(device=torch.device('cpu'), depth_check=False,
                               insertion_type='new', save_results=False)
        fake.enlarge_false = lambda *args, **kwargs: ReferenceMapping.enlarge_false(fake, *args, **kwargs)
        flow = torch.full((3, 3, 2), float('nan'))
        result = ReferenceMapping.insertion_mask(fake, view, flow, previous)
        self.assertFalse(result.any())
