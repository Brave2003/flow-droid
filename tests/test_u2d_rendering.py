import math
import unittest
from types import SimpleNamespace
import torch

from src.flow_droid.mapping.u2d_model import DynamicCloud
from src.flow_droid.rendering.u2d_renderer import render_scene, render_motion


def camera(device='cuda'):
    from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
    p = getProjectionMatrix2(.01, 100., 8., 8., 20., 20., 16, 16).to(device).T
    return SimpleNamespace(R=torch.eye(3, device=device), T=torch.zeros(3, device=device),
        fx=20., fy=20., cx=8., cy=8., FoVx=2*math.atan(16/40), FoVy=2*math.atan(16/40),
        image_width=16, image_height=16, world_view_transform=torch.eye(4, device=device),
        full_proj_transform=p, projection_matrix=p, camera_center=torch.zeros(3, device=device),
        cam_rot_delta=torch.nn.Parameter(torch.zeros(3, device=device)),
        cam_trans_delta=torch.nn.Parameter(torch.zeros(3, device=device)))


def static_model(device='cuda'):
    from thirdparty.gaussian_splatting.utils.sh_utils import RGB2SH
    return SimpleNamespace(get_xyz=torch.nn.Parameter(torch.tensor([[0., 0., 2.]], device=device)),
        get_scaling=torch.nn.Parameter(torch.full((1, 3), .1, device=device)),
        get_rotation=torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]], device=device)),
        get_opacity=torch.nn.Parameter(torch.full((1, 1), .9, device=device)),
        get_features=torch.nn.Parameter(RGB2SH(torch.tensor([[0., 0., 1.]], device=device))[:, None]),
        active_sh_degree=0, max_sh_degree=0)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA rasterizer required')
class RenderTests(unittest.TestCase):
    def setUp(self):
        self.camera = camera()
        self.static = static_model()
        self.pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False)
        self.bg = torch.zeros(3, device='cuda')
        self.cloud = DynamicCloud(device='cuda')
        self.cloud.begin_frame(0, 0.)

    def add_dynamic(self):
        self.cloud.append(torch.tensor([[0., 0., 1.]], device='cuda'),
                          torch.tensor([[1., 0., 0.]], device='cuda'),
                          torch.full((1, 3), .05, device='cuda'), frame=0, anchor=0)

    def test_empty_dynamic_joint_equals_native_static(self):
        from thirdparty.gaussian_splatting.gaussian_renderer import render
        native = render(self.camera, self.static, self.pipe, self.bg)
        result = render_scene(self.camera, self.static, self.cloud, 0, self.pipe, self.bg)
        torch.testing.assert_close(result['render'], native['render'], atol=1e-6, rtol=0)

    def test_joint_occludes_background_and_only_dynamic_receives_gradients(self):
        self.add_dynamic()
        result = render_scene(self.camera, self.static, self.cloud, 0, self.pipe, self.bg)
        rgb = result['render'][:, 8, 8]
        self.assertGreater(float(rgb[0]), float(rgb[2]))
        (result['render']-0.3).square().mean().backward()
        self.assertIsNotNone(self.cloud.color.grad)
        self.assertGreater(float(self.cloud.color.grad.abs().sum()), 0.)
        self.assertIsNone(self.static.get_xyz.grad)
        self.assertIsNone(self.static.get_features.grad)
        self.assertIsNone(self.camera.cam_rot_delta.grad)

    def test_rendered_motion_has_correct_sign_and_offset_gradient(self):
        self.add_dynamic()
        self.cloud.begin_frame(1, .1)
        with torch.no_grad():
            self.cloud.offsets['1'][0, 0] = .05
        result = render_motion(self.camera, self.camera, self.cloud, 0, 1, self.bg)
        self.assertAlmostEqual(float(result['flow'][0, 8, 8]), 1., places=4)
        result['flow'][:, 8, 8].sum().backward()
        self.assertGreater(float(self.cloud.offsets['1'].grad.abs().sum()), 0.)
        self.assertIsNone(self.cloud.opacity.grad)
        self.assertIsNone(self.cloud.scale.grad)
        self.assertIsNone(self.cloud.rotation.grad)

    def test_occluded_gaussian_cannot_receive_flow_gradient(self):
        self.add_dynamic()
        self.cloud.begin_frame(1, .1)
        with torch.no_grad():
            self.cloud.offsets['1'][0, 0] = .1
        foreground = torch.full((16, 16), .5, device='cuda')
        result = render_motion(self.camera, self.camera, self.cloud, 0, 1, self.bg,
                               source_depth=foreground, target_depth=foreground)
        result['flow'].sum().backward()
        self.assertEqual(float(self.cloud.offsets['1'].grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
