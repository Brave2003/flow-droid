import random
import unittest
import numpy as np
import torch
from src.flow_droid.mapping.opacity_ray_runtime import PairCycleSampler, accumulate_pair_mean


class RaySamplingTests(unittest.TestCase):
    def test_first_epoch_is_permutation_and_second_restarts(self):
        sampler=PairCycleSampler(37,seed=43)
        first=[]
        for _ in range(3): first.extend(sampler.draw(16))
        self.assertEqual(sorted(first[:37]),list(range(37)))
        self.assertEqual(len(set(first[37:])),len(first[37:]))

    def test_independent_sampler_leaves_main_random_unchanged(self):
        random.seed(43); np.random.seed(43); torch.manual_seed(43)
        py=random.getstate(); n=np.random.get_state(); t=torch.random.get_rng_state().clone()
        PairCycleSampler(50,seed=43).draw(16)
        self.assertEqual(py,random.getstate());after=np.random.get_state()
        self.assertEqual(n[0],after[0]);self.assertTrue(np.array_equal(n[1],after[1]));self.assertEqual(n[2:],after[2:])
        self.assertTrue(torch.equal(t,torch.random.get_rng_state()))

    def test_pair_mean_gradient_accumulates_with_positive_gradient(self):
        parameter=torch.nn.Parameter(torch.tensor(2.))
        raw,norms=accumulate_pair_mean([1.,3.],2.,[parameter],lambda x:parameter*x)
        (2*parameter).backward()
        self.assertAlmostEqual(float(parameter.grad),6.)
        self.assertEqual([float(x) for x in raw],[2.,6.])
        self.assertEqual(len(norms),2)

    def test_reject_empty_and_invalid_batch(self):
        with self.assertRaises(ValueError): PairCycleSampler(0,seed=43)
        with self.assertRaises(ValueError): PairCycleSampler(5,seed=43).draw(0)

if __name__=='__main__':unittest.main()
