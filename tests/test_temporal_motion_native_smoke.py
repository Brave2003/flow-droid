"""Minimal native CUDA gate for the opt-in mapper motion package."""
import tempfile
import unittest
from pathlib import Path

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA native gate')
class TemporalMotionNativeSmoke(unittest.TestCase):
    def test_native_birth_evidence_revision_flow_and_checkpoint(self):
        from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
        from src.flow_droid.mapping.checkpoint import load_map
        from test_u2d_rendering import camera

        calls = []
        def flow(a, b):
            calls.append(1)
            return torch.zeros_like(a[:2])

        with tempfile.TemporaryDirectory() as output, tempfile.TemporaryDirectory() as restored:
            backend = Flow4DBackend(dict(init_iterations=1, iterations=1, refine_iterations=1,
                pcd_downsample_init=1, pcd_downsample=1, nonrigid_evidence=True,
                temporal_motion_support=True, sparse_flow=True, save_images=False),
                'cuda:0', output, nframes=30, flow_estimator=flow)
            rgb = torch.full((3, 16, 16), .5, device='cuda')
            depth = torch.ones(16, 16, device='cuda')
            u = depth * .1
            u[:, 8:] = .9
            u[0, 0] = float('nan')
            backend.step(0, camera(), rgb, depth, u)
            backend.step(1, camera(), rgb, depth * 1.1, depth * .1)
            cur = backend.viewpoints[1]
            self.assertTrue(bool((cur.nonrigid_evidence == 2).any()))
            self.assertTrue(bool(cur.motion_protected.any()))
            backend.update_evidence_uncertainty(1, depth * .1, 2)
            self.assertTrue(bool((~cur.motion_mask & cur.motion_protected).any()))
            backend.refresh_revised_evidence(2)
            self.assertEqual(len(calls), 2)
            loss = backend.sparse_flow_loss(cur)
            self.assertTrue(bool(torch.isfinite(loss)))
            backend.save()
            loaded = load_map(Path(output) / 'flow4d_map.pt', restored, 'cuda:0',
                              trainable=True, flow_estimator=flow)
            self.assertTrue(torch.equal(loaded.viewpoints[1].motion_protected, cur.motion_protected))
            self.assertTrue(torch.equal(loaded.viewpoints[1].u_known_mask, cur.u_known_mask))
            loaded.color_refinement()
            self.assertTrue(bool(torch.isfinite(loaded.gaussians.get_xyz).all()))
