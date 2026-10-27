"""Uncertain RGB-D must reach mapping without becoming a motion label."""
import unittest
from types import SimpleNamespace

import torch

from src.flow_droid.mapping.u2d_geometry import split_observation, scene_flow_pairs, normalized_flow_loss


def camera():
    return SimpleNamespace(R=torch.eye(3), T=torch.zeros(3), fx=10., fy=10., cx=2., cy=2.)


class RoutingTests(unittest.TestCase):
    def test_flow_loss_uses_resolution_independent_flow4d_coordinates(self):
        losses = []
        for h, w in ((4, 8), (8, 16)):
            predicted = torch.empty(2, h, w)
            predicted[0] = w*.1
            predicted[1] = h*.1
            predicted.requires_grad_()
            loss = normalized_flow_loss(predicted, torch.zeros_like(predicted), torch.ones(h, w, dtype=torch.bool))
            self.assertAlmostEqual(float(loss), .2, places=6)
            loss.backward()
            self.assertGreater(float(predicted.grad.abs().sum()), 0.)
            losses.append(float(loss))
        self.assertAlmostEqual(losses[0], losses[1], places=6)
    def test_high_u_keeps_raw_depth_for_dynamic_not_static(self):
        depth = torch.ones(5, 5)
        u = torch.full((5, 5), .2)
        u[2, 2] = .9
        u[0, 0] = float('nan')
        before = depth.clone()
        static, candidate = split_observation(u, depth)
        self.assertEqual(float(static[2, 2]), 0.)
        self.assertTrue(bool(candidate[2, 2]))
        self.assertFalse(bool(candidate[0, 0]))
        self.assertEqual(float(static[1, 1]), 1.)
        torch.testing.assert_close(depth, before)

    def test_bad_depth_is_neither_static_nor_dynamic_surface(self):
        depth = torch.tensor([[0., float('nan'), -1., 2.]])
        static, candidate = split_observation(torch.ones_like(depth), depth)
        self.assertEqual(candidate.tolist(), [[False, False, False, True]])
        self.assertTrue(bool((static == 0).all()))

    def test_translation_uses_measured_target_depth(self):
        flow = torch.zeros(2, 5, 5)
        flow[0] = 1.
        backward = -flow
        pairs = scene_flow_pairs(torch.tensor([[0., 0., 1.]]), camera(),
                                 camera(), torch.ones(5, 5), torch.ones(5, 5),
                                 flow, backward)
        self.assertEqual(pairs['valid'].tolist(), [True])
        torch.testing.assert_close(pairs['target'], torch.tensor([[.1, 0., 1.]]))

    def test_inconsistent_flow_and_occluded_source_rejected(self):
        pairs = scene_flow_pairs(torch.tensor([[0., 0., 2.]]), camera(),
                                 camera(), torch.ones(5, 5), torch.ones(5, 5),
                                 torch.zeros(2, 5, 5), torch.zeros(2, 5, 5))
        self.assertFalse(bool(pairs['valid'][0]))
        flow = torch.ones(2, 5, 5) * 2
        pairs = scene_flow_pairs(torch.tensor([[0., 0., 1.]]), camera(),
                                 camera(), torch.ones(5, 5), torch.ones(5, 5),
                                 flow, flow)
        self.assertFalse(bool(pairs['valid'][0]))


if __name__ == '__main__':
    unittest.main()
