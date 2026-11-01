import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.flow_droid.mapping.deformation_prior import DeformationPrior


class DeformationPriorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.arrays = dict(dynamic_row_ids=np.array([0, 2], dtype=np.int64),
                           scale_ref=np.array([1., 1.], dtype=np.float32),
                           scale_supported=np.array([True, False]),
                           edges=np.array([[0, 1]], dtype=np.int32),
                           edge_reference=np.array([1.], dtype=np.float32),
                           edge_weights=np.array([1.], dtype=np.float32),
                           edge_available_frame=np.array([4], dtype=np.int32))
        self.write_cache()

    def write_cache(self):
        self.path = self.root / 'ref.npz'
        np.savez(self.path, **self.arrays)
        self.meta = self.root / 'ref.json'
        self.meta.write_text(json.dumps(dict(schema='flow4d-deformation-reference-cache-v2',
            before_sha256='parent', training_frame_ids=[1, 4],
            reference_cache_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())))

    def prior(self, scale=1., edge=1., scope='supported', rows=(0, 2)):
        return DeformationPrior.load(self.path, self.meta, 'parent', torch.tensor(rows), [1, 4],
                                     scale_weight=scale, edge_weight=edge, scale_scope=scope)

    def model(self, scales=None, points=None):
        return SimpleNamespace(dygs=torch.tensor([True, False, True]),
            _scaling=torch.nn.Parameter(torch.log(torch.tensor(scales or [[1., 1., 1.]] * 3))),
            get_xyz=torch.nn.Parameter(torch.tensor(points or [[0., 0., 0.], [9., 9., 9.], [1., 0., 0.]])),
            unique_kfIDs=torch.tensor([1, 1, 1]))

    def test_scale_limit_and_restoring_gradient(self):
        m=self.model(scales=[[2., 1., 1.], [1., 1., 1.], [1., 1., 1.]])
        loss=self.prior(edge=0).loss(m, 4, torch.zeros(2, 3)); loss.backward()
        self.assertGreater(float(loss), 0.)
        self.assertGreater(float(m._scaling.grad[0, 0]), 0.)
        self.assertEqual(float(m._scaling.grad[2].abs().sum()), 0.)
        self.assertEqual(float(self.prior(edge=0).loss(self.model(), 4, torch.zeros(2, 3))), 0.)

    def test_rigid_motion_invariance_and_stretch_gradient(self):
        prior=self.prior(scale=0); m=self.model(points=[[5., 6., 0.], [9., 9., 9.], [5., 7., 0.]])
        self.assertAlmostEqual(float(prior.loss(m, 4, torch.zeros(2, 3))), 0., places=7)
        m=self.model(points=[[0., 0., 0.], [9., 9., 9.], [2., 0., 0.]])
        loss=prior.loss(m, 4, torch.zeros(2, 3)); loss.backward()
        self.assertGreater(float(loss), 0.)
        self.assertGreater(float(m.get_xyz.grad[2, 0]), 0.)
        self.assertEqual(float(prior.loss(m, 1, torch.zeros(2, 3))), 0.)

    def test_empty_graph_and_unsupported_are_finite(self):
        self.arrays.update(edges=np.empty((0, 2), np.int32), edge_reference=np.empty(0, np.float32),
                           edge_weights=np.empty(0, np.float32), edge_available_frame=np.empty(0, np.int32),
                           scale_supported=np.array([False, False]))
        self.write_cache(); m=self.model(); loss=self.prior().loss(m, 4, torch.zeros(2, 3))
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(float(loss), 0.)

    def test_identity_and_cache_mismatch_fail_closed(self):
        with self.assertRaises(ValueError): self.prior(rows=(0, 1))
        self.path.write_bytes(self.path.read_bytes()+b'bad')
        with self.assertRaises(ValueError): self.prior()

    def test_loading_and_loss_do_not_consume_random_streams(self):
        random.seed(43); np.random.seed(43); torch.manual_seed(43)
        py, np_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()
        self.prior().loss(self.model(), 4, torch.zeros(2, 3))
        self.assertEqual(py, random.getstate())
        after = np.random.get_state()
        self.assertEqual(np_state[0], after[0]); self.assertTrue(np.array_equal(np_state[1], after[1])); self.assertEqual(np_state[2:], after[2:])
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))

    def test_invalid_weights_and_refs_fail(self):
        with self.assertRaises(ValueError): self.prior(scale=-1)
        self.arrays['scale_ref'][0]=0; self.write_cache()
        with self.assertRaises(ValueError): self.prior()


if __name__ == '__main__': unittest.main()
