import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
from src.flow_droid.mapping.mask_source import configure_mask_source
from src.flow_droid.mapping.nonrigid_evidence import motion_dynamic, motion_known, motion_static
from src.flow_droid.mapping.reference.mapping import ReferenceMapping
from src.flow_droid.mapping.reference.mapping_loss import motion_bce


def camera(uncertainty, source='u_only'):
    options = {'mask_source': source}
    configure_mask_source(options)
    fake = SimpleNamespace(
        options=options, device=torch.device('cpu'), gaussians=SimpleNamespace(nframes=10),
        pose_window=0, prebirth_pose_iterations=0, bidirectional_score=False,
        temporal_motion_support=False, nonrigid_evidence=False,
    )
    eye = torch.eye(4)
    view = SimpleNamespace(
        R=torch.eye(3), T=torch.zeros(3), fx=1., fy=1., cx=1., cy=1.,
        FoVx=1., FoVy=1., image_width=3, image_height=3,
        world_view_transform=eye, full_proj_transform=eye,
        projection_matrix=eye, camera_center=torch.zeros(3),
    )
    return Flow4DBackend._camera(fake, 1, view, torch.zeros(3, 3, 3),
                                 torch.ones(3, 3), uncertainty)


class UncertaintyOnlyUnknownTests(unittest.TestCase):
    def setUp(self):
        self.u = torch.tensor([[float('nan'), float('inf'), .7],
                               [.8, .2, .8], [.2, .2, .2]])
        self.view = camera(self.u)

    def test_camera_keeps_unknown_neither_static_nor_dynamic(self):
        self.assertFalse(bool(motion_known(self.view)[0, :2].any()))
        self.assertFalse(bool(motion_static(self.view)[0, :2].any()))
        self.assertFalse(bool(motion_dynamic(self.view)[0, :2].any()))
        self.assertTrue(bool(motion_static(self.view)[0, 2]))
        self.assertTrue(bool(motion_dynamic(self.view)[1, 0]))
        self.assertFalse(self.view.backend.nonrigid_evidence)
        self.assertFalse(self.view.backend.temporal_motion_support)

    def test_unknown_does_not_create_gaussians(self):
        class FakeGaussians:
            def create_pcd_from_image(self, view, init, depthmap, new_mask):
                self.depth = depthmap.copy()
                return (torch.empty(0, 3),)
        fake = SimpleNamespace(gaussians=FakeGaussians(), device=torch.device('cpu'))
        self.assertEqual(Flow4DBackend._insert(fake, self.view, True), 0)
        self.assertEqual(fake.gaussians.depth[0, 0], 0.)
        self.assertEqual(fake.gaussians.depth[0, 1], 0.)
        self.assertEqual(fake.gaussians.depth[0, 2], 1.)

    def test_unknown_does_not_supervise_dynamic_opacity(self):
        prediction = torch.full((1, 3, 3), .5, requires_grad=True)
        motion_bce(prediction, self.view).backward()
        self.assertEqual(float(prediction.grad[0, 0, 0]), 0.)
        self.assertEqual(float(prediction.grad[0, 0, 1]), 0.)
        self.assertNotEqual(float(prediction.grad[0, 1, 0]), 0.)

    def test_unknown_previous_correspondence_does_not_authorize_birth(self):
        previous = camera(torch.tensor([[float('nan'), .2, .2], [.2, .2, .2], [.2, .2, .2]]))
        current = camera(torch.ones(3, 3))
        fake = SimpleNamespace(device=torch.device('cpu'), depth_check=False,
                               insertion_type='new', save_results=False)
        fake.enlarge_false = lambda mask, **kwargs: (torch.ones_like(mask), torch.zeros_like(mask))
        accepted = ReferenceMapping.insertion_mask(fake, current, torch.zeros(3, 3, 2), previous)
        self.assertFalse(bool(accepted[0, 0]))
        self.assertTrue(bool(accepted[1, 1]))

    def test_none_mask_policy_remains_fully_known(self):
        view = camera(self.u, 'none')
        self.assertTrue(bool(motion_known(view).all()))
        self.assertTrue(bool(motion_static(view).all()))
        self.assertFalse(bool(motion_dynamic(view).any()))


if __name__ == '__main__':
    unittest.main()
