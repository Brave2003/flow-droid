"""Independent RGB-D/flow observations, never fitted-offset motion labels."""
import torch
import torch.nn.functional as F


def split_observation(uncertainty, measured_depth, threshold=.7):
    """Return a static depth COPY and a high-U candidate mask, not motion truth."""
    if uncertainty.shape != measured_depth.shape:
        uncertainty = F.interpolate(uncertainty[None, None].float(),
                                    measured_depth.shape, mode='bilinear',
                                    align_corners=False)[0, 0]
    valid = torch.isfinite(measured_depth) & (measured_depth > 0)
    known = torch.isfinite(uncertainty)
    candidate = valid & known & (uncertainty > threshold)
    static = torch.where(valid & known & ~candidate, measured_depth,
                         torch.zeros_like(measured_depth))
    return static, candidate


def tcw(camera, device=None):
    matrix = torch.eye(4, device=device or camera.R.device)
    matrix[:3, :3] = camera.R.detach().to(matrix)
    matrix[:3, 3] = camera.T.detach().to(matrix)
    return matrix


def project(points, camera):
    matrix = tcw(camera, points.device)
    local = points @ matrix[:3, :3].T + matrix[:3, 3]
    z = local[:, 2]
    safe = z.clamp_min(1e-6)
    uv = torch.stack((camera.fx * local[:, 0] / safe + camera.cx,
                      camera.fy * local[:, 1] / safe + camera.cy), -1)
    return uv, z


def unproject(uv, depth, camera):
    local = torch.stack(((uv[:, 0] - camera.cx) * depth / camera.fx,
                         (uv[:, 1] - camera.cy) * depth / camera.fy, depth), -1)
    matrix = torch.linalg.inv(tcw(camera, uv.device))
    return local @ matrix[:3, :3].T + matrix[:3, 3]


def sample(image, uv):
    """Bilinear sample CxHxW, returning NxC; caller checks image bounds."""
    if image.ndim == 2:
        image = image[None]
    h, w = image.shape[-2:]
    safe_uv = torch.nan_to_num(uv, nan=-100., posinf=-100., neginf=-100.)
    grid = torch.stack((2 * safe_uv[:, 0] / max(w - 1, 1) - 1,
                        2 * safe_uv[:, 1] / max(h - 1, 1) - 1), -1)
    return F.grid_sample(image[None].float(), grid[None, None],
                         align_corners=True, padding_mode='zeros')[0, :, 0].T


def normalized_flow_loss(predicted, observed, valid):
    """Flow4D supervision is 2*flow/[W,H], not a raw-pixel loss weight.

    Keep matching/visibility in pixels; normalize only the optimization residual
    so a resolution change cannot silently change its strength.
    """
    if predicted.shape != observed.shape or valid.shape != predicted.shape[-2:]:
        raise ValueError('flow loss shapes differ')
    if not bool(valid.any()):
        return predicted.sum()*0.
    h, w = valid.shape
    scale = predicted.new_tensor([2./w, 2./h])[:, None]
    return ((predicted[:, valid]-observed[:, valid])*scale).abs().mean()


@torch.no_grad()
def scene_flow_pairs(points, previous_camera, camera, previous_depth, depth,
                     forward, backward, fb_threshold=1.5, depth_tolerance=.03):
    """Lift observed flow with target measured depth, preserving camera motion.

    High U only selects candidates elsewhere. Correspondence visibility is
    checked against *previous measured depth*, not a learned opacity or U.
    """
    h, w = previous_depth.shape
    if depth.shape != (h, w) or forward.shape != (2, h, w) or backward.shape != forward.shape:
        raise ValueError('depth/flow shapes must agree')
    uv, z = project(points.detach(), previous_camera)
    observed = sample(forward, uv)
    target_uv = uv + observed
    reverse = sample(backward, target_uv)
    source_z = sample(previous_depth, uv)[:, 0]
    target_z = sample(depth, target_uv)[:, 0]
    valid = (torch.isfinite(uv).all(-1) & torch.isfinite(observed).all(-1)
             & torch.isfinite(reverse).all(-1) & (z > 0)
             & torch.isfinite(source_z) & torch.isfinite(target_z)
             & (source_z > 0) & (target_z > 0))
    for coordinates in (uv, target_uv):
        valid &= ((coordinates[:, 0] >= 0) & (coordinates[:, 0] <= w - 1)
                  & (coordinates[:, 1] >= 0) & (coordinates[:, 1] <= h - 1))
    valid &= (z - source_z).abs() <= depth_tolerance + .01 * source_z
    valid &= (observed + reverse).norm(dim=-1) <= fb_threshold
    target = unproject(target_uv, torch.nan_to_num(target_z), camera)
    return {'target': target.detach(), 'valid': valid, 'source_uv': uv,
            'target_uv': target_uv, 'flow': observed}
