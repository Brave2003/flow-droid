"""CPU regression coverage for the bounded timestamp evidence cache."""
import unittest
from types import SimpleNamespace

import torch


from src.flow_droid.tracking.geometric_frontend import GeometryFrontend


class CountingFlow:
    def __init__(self):
        self.calls = 0

    def __call__(self, a, b):
        self.calls += 1
        return torch.zeros((2, *a.shape[-2:]), dtype=torch.float32)


class GeometryEvidenceCacheTest(unittest.TestCase):
    def setUp(self):
        self.flow = CountingFlow()
        self.helper = GeometryFrontend(SimpleNamespace(), {'ba_weights': True}, estimator=self.flow)
        self.image = torch.zeros((3, 8, 8))
        self.depth = torch.ones((8, 8))
        self.k = (8., 8., 4., 4.)

    def pair(self, i, depth=True):
        return self.helper.pair_evidence(self.image, self.image, self.depth if depth else None,
                                         self.depth, self.k, key=(2 * i, 2 * i + 1))

    def test_two_ba_style_passes_reuse_200_pairs(self):
        first = [self.pair(i) for i in range(200)]
        self.assertEqual(self.flow.calls, 400)
        second = [self.pair(i) for i in range(200)]
        self.assertEqual(self.flow.calls, 400)
        for a, b in zip(first, second):
            self.assertEqual(a['summary'], b['summary'])
            self.assertEqual(a['transform'], b['transform'])
            for key in ('support', 'static_reliability', 'conflict'):
                self.assertTrue(torch.equal(a[key], b[key]))
        self.assertEqual((self.helper.cache_misses, self.helper.cache_hits, self.helper.raft_forward_count), (200, 200, 400))

    def test_lru_bounded_and_evicts_oldest(self):
        for i in range(513):
            self.pair(i)
        self.assertEqual(len(self.helper.cache), 512)
        self.assertEqual(self.flow.calls, 1026)
        self.pair(0)
        self.assertEqual(len(self.helper.cache), 512)
        self.assertEqual(self.flow.calls, 1028)
        self.assertEqual(self.helper.raft_forward_count, 1028)

    def test_unknown_depth_counts_miss_without_raft(self):
        self.pair(0, depth=False)
        self.pair(0, depth=False)
        self.assertEqual((self.helper.cache_misses, self.helper.cache_hits, self.helper.raft_forward_count), (2, 0, 0))
        self.assertEqual(self.flow.calls, 0)
        self.assertEqual(len(self.helper.cache), 0)


if __name__ == '__main__':
    unittest.main()
