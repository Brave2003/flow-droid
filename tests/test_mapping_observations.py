import unittest

import torch


class MappingObservationTests(unittest.TestCase):
    def test_sampling_keeps_source_nodes_and_disjoint_validation_inputs(self):
        from src.flow_droid.mapping.observations import observation_ids
        self.assertEqual(observation_ids(10,[0,6,9],3),[0,1,4,6,7,9])
        for count,nodes,stride in [(10,[6,0],3),(10,[0,10],3),(10,[0,6],0)]:
            with self.assertRaises(ValueError):
                observation_ids(count,nodes,stride)

    def test_backward_flow_warp_moves_high_uncertainty_without_new_evidence_at_border(self):
        from src.flow_droid.mapping.observations import warp_uncertainty
        previous=torch.zeros(4,5);previous[:,2]=.9
        flow=torch.zeros(2,4,5);flow[0]=-1
        warped=warp_uncertainty(previous,flow)
        torch.testing.assert_close(warped[:,3],torch.full((4,),.9))
        torch.testing.assert_close(warped[:,0],torch.zeros(4))
        torch.testing.assert_close(warp_uncertainty(previous,flow*0),previous)


if __name__=='__main__':
    unittest.main()
