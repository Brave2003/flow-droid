"""One-pass alpha compositing; static parameters remain fixed in dynamic steps."""
import math
import torch

from src.flow_droid.mapping.u2d_geometry import project, sample


def static_state(model):
    if model.active_sh_degree != 0:
        raise ValueError('joint dynamic reconstruction currently requires SH degree 0')
    scale = model.get_scaling.detach()
    if scale.shape[-1] == 1:
        scale = scale.expand(-1, 3)
    return {'xyz': model.get_xyz.detach(), 'scale': scale,
            'rotation': model.get_rotation.detach(), 'opacity': model.get_opacity.detach(),
            'color': (model.get_features.detach()[:, 0] * .28209479177387814 + .5).clamp_min(0)}


def rasterize(camera, state, background, features=None):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    if len(state['xyz']) == 0:
        h, w = camera.image_height, camera.image_width
        zero = torch.zeros(1, h, w, device=background.device)
        return {'render': background[:, None, None].expand(3, h, w), 'depth': zero,
                'opacity': zero, 'radii': torch.empty(0, device=background.device)}
    settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height), image_width=int(camera.image_width),
        tanfovx=math.tan(camera.FoVx*.5), tanfovy=math.tan(camera.FoVy*.5),
        bg=background, scale_modifier=1., viewmatrix=camera.world_view_transform.detach(),
        projmatrix=camera.full_proj_transform.detach(), projmatrix_raw=camera.projection_matrix.detach(),
        sh_degree=0, campos=camera.camera_center.detach(), prefiltered=False, debug=False)
    screen = torch.zeros_like(state['xyz'], requires_grad=True)
    rgb, radii, depth, opacity, touched = GaussianRasterizer(settings)(
        means3D=state['xyz'], means2D=screen, shs=None,
        colors_precomp=(state['color'] if features is None else features).contiguous(),
        opacities=state['opacity'].contiguous(), scales=state['scale'].contiguous(),
        rotations=state['rotation'].contiguous(), cov3D_precomp=None,
        theta=camera.cam_rot_delta.detach(), rho=camera.cam_trans_delta.detach())
    return {'render': rgb, 'depth': depth, 'opacity': opacity, 'radii': radii,
            'n_touched': touched, 'viewspace_points': screen,
            'visibility_filter': radii > 0}


def render_scene(camera, static, dynamic, frame, pipe, background, mode='joint'):
    if mode == 'static':
        from thirdparty.gaussian_splatting.gaussian_renderer import render
        return render(camera, static, pipe, background)
    if mode not in ('dynamic', 'joint'):
        raise ValueError('render mode must be static, dynamic or joint')
    state = dynamic.state(frame)
    if mode == 'joint' and static is not None:
        fixed = static_state(static)
        state = {name: torch.cat((fixed[name], state[name]), 0) for name in fixed}
    return rasterize(camera, state, background)


def render_motion(source_camera, target_camera, dynamic, source, target, background,
                  *, source_depth=None, target_depth=None, train_frame=None,
                  static=None, flow4d=False):
    """Rasterize per-Gaussian projected displacement, as in Flow4D render_flow.

    Signed precomputed features avoid SH color clamping. Normalize by alpha;
    the observation validity mask, not rendered alpha, selects supervision.
    Only dynamic surfaces are rendered; measured-depth checks remove occlusion.
    """
    first = dynamic.state(source, detach_offsets=train_frame is not None and source != train_frame)
    second = dynamic.state(target, detach_offsets=train_frame is not None and target != train_frame)
    uv1, z1 = project(first['xyz'], source_camera)
    uv2, z2 = project(second['xyz'], target_camera)
    valid = ((dynamic.birth <= min(source, target)) & (z1 > 0) & (z2 > 0))
    for uv, z, measured in ((uv1, z1, source_depth), (uv2, z2, target_depth)):
        if measured is not None:
            depth = sample(measured, uv)[:, 0].detach()
            h, w = measured.shape
            valid &= (torch.isfinite(depth) & (depth > 0)
                      & (uv[:, 0] >= 0) & (uv[:, 0] <= w-1)
                      & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)
                      & ((z.detach()-depth).abs() <= .03+.01*depth))
    state = dict(first)
    # Flow4D optimizes motion here, not opacity/shape to evade correspondence.
    state['opacity'] = first['opacity'].detach()*valid[:, None]
    state['scale'] = first['scale'].detach()
    state['rotation'] = first['rotation'].detach()
    features = torch.cat((uv2-uv1, torch.ones_like(z1[:, None])), -1)
    if flow4d:
        # Flow4D renders NDC displacement, raw alpha-composited, with static
        # surfaces present for occlusion. Appearance cannot evade flow loss.
        features = features*features.new_tensor([2./source_camera.image_width,
                                                2./source_camera.image_height, 1.])
        if static is not None:
            fixed = static_state(static)
            a, _ = project(fixed['xyz'], source_camera)
            b, _ = project(fixed['xyz'], target_camera)
            fixed_features = torch.cat((b-a, torch.zeros_like(a[:, :1])), -1)
            fixed_features *= fixed_features.new_tensor([2./source_camera.image_width,
                                                        2./source_camera.image_height, 1.])
            features = torch.cat((fixed_features, features))
            state = {name: torch.cat((fixed[name], state[name])) for name in fixed}
    result = rasterize(source_camera, state, torch.zeros_like(background), features)
    result['flow'] = (result['render'][:2] if flow4d else
                      result['render'][:2] / result['opacity'].clamp_min(1e-6))
    return result
