"""Measured-depth, cached-flow evidence for an effective backend motion mask."""
import torch

from .u2d_geometry import project, sample, unproject


def motion_known(camera):
    if getattr(camera, 'temporal_motion', False):
        return camera.u_known_mask | camera.motion_protected
    if getattr(camera, 'uncertainty_only', False):
        return camera.u_known_mask
    return torch.ones_like(camera.motion_mask, dtype=torch.bool)


def motion_static(camera):
    return camera.motion_mask & motion_known(camera)


def motion_dynamic(camera):
    return ~camera.motion_mask & motion_known(camera)


def effective_static(u_static, evidence):
    if u_static.shape != evidence.shape:
        raise ValueError('U mask and evidence dimensions must agree')
    return u_static.bool() & (evidence != 2)


@torch.no_grad()
def temporal_motion_support(evidence, previous_support, backward):
    """Transport support current-to-previous, only through reliable matches."""
    h, w = evidence.shape
    if previous_support.shape != (h, w) or backward.shape != (2, h, w):
        raise ValueError('temporal support shapes must agree')
    yy, xx = torch.meshgrid(torch.arange(h, device=evidence.device),
                            torch.arange(w, device=evidence.device), indexing='ij')
    endpoint = torch.stack((xx, yy), -1).reshape(-1, 2).float() + backward.permute(1, 2, 0).reshape(-1, 2)
    valid = (torch.isfinite(endpoint).all(-1) & (endpoint[:, 0] >= 0) &
             (endpoint[:, 0] <= w - 1) & (endpoint[:, 1] >= 0) & (endpoint[:, 1] <= h - 1))
    warped = sample(previous_support.float(), torch.nan_to_num(endpoint, nan=-100., posinf=-100., neginf=-100.))[:, 0]
    return (evidence == 2) | ((evidence != 0) & valid.reshape(h, w) & (warped.reshape(h, w) > .999))


@torch.no_grad()
def temporal_bidirectional_score(u_static, evidence, previous_streak, previous_protected, backward, u_known=None):
    """Fuse causal history at actual current-to-previous flow endpoints.

    A dynamic observation protects its tracked history from later rigid demotion.
    Unknown correspondence resets support and never creates a static decision.
    """
    h, w = u_static.shape
    if (evidence.shape != (h, w) or previous_streak.shape != (h, w)
            or previous_protected.shape != (h, w) or backward.shape != (2, h, w)):
        raise ValueError('temporal evidence shapes must agree')
    yy, xx = torch.meshgrid(torch.arange(h, device=u_static.device),
                            torch.arange(w, device=u_static.device), indexing='ij')
    uv = torch.stack((xx, yy), -1).reshape(-1, 2).float()
    endpoint = uv + backward.permute(1, 2, 0).reshape(-1, 2)
    valid = (torch.isfinite(endpoint).all(-1) & (endpoint[:, 0] >= 0)
             & (endpoint[:, 0] <= w - 1) & (endpoint[:, 1] >= 0)
             & (endpoint[:, 1] <= h - 1)).reshape(h, w)
    warped_streak = sample(previous_streak.float(), endpoint)[:, 0].reshape(h, w)
    warped_protected = sample(previous_protected.float(), endpoint)[:, 0].reshape(h, w)
    rigid = (evidence == 1) & valid
    streak = torch.where(rigid, warped_streak.floor().clamp(0, 2).to(torch.uint8) + 1,
                         torch.zeros_like(evidence))
    protected = (valid & (warped_protected > 0)) | (evidence == 2)
    known = torch.ones_like(u_static, dtype=torch.bool) if u_known is None else u_known.bool()
    if known.shape != (h, w):
        raise ValueError('uncertainty validity shape must agree')
    corrected = known & (~u_static.bool()) & rigid & (streak >= 3) & ~protected
    mask = (u_static.bool() & (evidence != 2)) | corrected
    return mask, streak, protected


def _depth_support(depth, xy):
    """Four real neighboring depths only; never fill holes or cross invalid borders."""
    h, w = depth.shape
    safe = torch.nan_to_num(xy, nan=-100., posinf=-100., neginf=-100.)
    x0 = safe[:, 0].floor().long()
    y0 = safe[:, 1].floor().long()
    inside = ((x0 >= 0) & (x0 + 1 < w) & (y0 >= 0) & (y0 + 1 < h)
              & torch.isfinite(xy).all(-1))
    x0 = x0.clamp(0, w - 2)
    y0 = y0.clamp(0, h - 2)
    values = torch.stack((depth[y0, x0], depth[y0, x0 + 1],
                          depth[y0 + 1, x0], depth[y0 + 1, x0 + 1]), dim=1)
    valid = inside & torch.isfinite(values).all(-1) & (values > .01).all(-1)
    return valid, values.max(dim=1).values - values.min(dim=1).values


@torch.no_grad()
def classify_nonrigid(current_depth, previous_depth, forward, backward,
                      current_camera, previous_camera):
    """Return 0 unknown, 1 reliable rigid, 2 reliable non-rigid per current pixel.

    Cache directions are forward=past-to-current, backward=current-to-past,
    both in pixels. All geometry uses actual measured depths and current
    available W2C transforms; this never calls a flow estimator.
    """
    if current_depth.ndim != 2 or previous_depth.shape != current_depth.shape:
        raise ValueError('measured depths must have the same HxW shape')
    h, w = current_depth.shape
    if h < 2 or w < 2 or forward.shape != (2, h, w) or backward.shape != (2, h, w):
        raise ValueError('bidirectional pixel flows must match measured depth')
    yy, xx = torch.meshgrid(torch.arange(h, device=current_depth.device),
                            torch.arange(w, device=current_depth.device), indexing='ij')
    uv = torch.stack((xx, yy), dim=-1).reshape(-1, 2).float()
    flow = backward.permute(1, 2, 0).reshape(-1, 2)
    matched_uv = uv + flow
    reverse = sample(forward, matched_uv)
    current_z = current_depth.reshape(-1)
    previous_z = sample(previous_depth, matched_uv)[:, 0]
    current_support, current_spread = _depth_support(current_depth, uv)
    previous_support, previous_spread = _depth_support(previous_depth, matched_uv)
    tolerance = .03 + .01 * torch.maximum(current_z, previous_z)
    valid = (current_support & previous_support & torch.isfinite(flow).all(-1)
             & torch.isfinite(reverse).all(-1) & torch.isfinite(current_z)
             & torch.isfinite(previous_z) & (current_z > .01) & (previous_z > .01)
             & (current_spread <= tolerance) & (previous_spread <= tolerance)
             & ((flow + reverse).norm(dim=1) <= 1.5))
    world_current = unproject(uv, torch.nan_to_num(current_z), current_camera)
    world_previous = unproject(matched_uv, torch.nan_to_num(previous_z), previous_camera)
    rigid_uv, rigid_z = project(world_current, previous_camera)
    valid &= (torch.isfinite(rigid_uv).all(-1) & torch.isfinite(rigid_z) & (rigid_z > 0)
              & (rigid_uv[:, 0] >= 0) & (rigid_uv[:, 0] <= w - 1)
              & (rigid_uv[:, 1] >= 0) & (rigid_uv[:, 1] <= h - 1))
    displacement = (world_current - world_previous).norm(dim=1)
    pixel_residual = (matched_uv - rigid_uv).norm(dim=1)
    axial_residual = (previous_z - rigid_z).abs()
    nonrigid = valid & (displacement > tolerance) & ((pixel_residual > 1.5) | (axial_residual > tolerance))
    state = torch.zeros(h * w, dtype=torch.uint8, device=current_depth.device)
    state[valid] = 1
    state[nonrigid] = 2
    return state.reshape(h, w)


def initialize_camera_evidence(camera, u_static, available_frame=None):
    camera.u_static_mask = u_static.detach().clone().bool()
    camera.nonrigid_evidence = torch.zeros_like(camera.u_static_mask, dtype=torch.uint8)
    camera.evidence_anchor = None
    camera.evidence_flow_available = False
    camera.evidence_available_frame = available_frame
    camera.u_available_frame = available_frame
    camera.evidence_current_pose = None
    camera.evidence_anchor_pose = None
    camera.motion_mask = camera.u_static_mask.clone()
    camera.rigid_streak = torch.zeros_like(camera.u_static_mask, dtype=torch.uint8)
    camera.motion_protected = torch.zeros_like(camera.u_static_mask)
    camera.temporal_motion = False
    camera.evidence_version = 0
    camera.evidence_anchor_version = None


def update_camera_uncertainty(camera, u_static, available_frame=None):
    if (getattr(camera, 'temporal_motion', False) and available_frame is not None
            and camera.u_available_frame is not None and int(available_frame) < camera.u_available_frame):
        raise ValueError('older uncertainty version')
    camera.u_available_frame = int(available_frame) if available_frame is not None else None
    camera.u_static_mask = u_static.detach().clone().bool()
    camera.motion_mask = effective_static(camera.u_static_mask, camera.nonrigid_evidence)
    if getattr(camera, 'temporal_motion', False):
        camera.motion_mask &= ~camera.motion_protected
    if getattr(camera, 'bidirectional_score', False):
        camera.motion_mask |= (camera.u_known_mask & ~camera.u_static_mask & (camera.nonrigid_evidence == 1)
                               & (camera.rigid_streak >= 3) & ~camera.motion_protected)


def refresh_camera_evidence(camera, previous, flow_pair, available_frame, bidirectional_score=False, temporal_motion=False):
    """Refresh from an already-computed pixel-flow pair; None means unknown."""
    from .u2d_geometry import tcw
    if int(previous.uid) >= int(camera.uid) or available_frame is None or int(available_frame) < int(camera.uid):
        raise ValueError('evidence anchor and observation must already be available')
    if (temporal_motion and camera.evidence_available_frame is not None
            and int(available_frame) < camera.evidence_available_frame):
        raise ValueError('older evidence version')
    camera.evidence_anchor = int(previous.uid)
    if (bidirectional_score or temporal_motion) and getattr(previous, 'evidence_available_frame', None) is not None and previous.evidence_available_frame > int(available_frame):
        raise ValueError('previous evidence is not yet available')
    camera.bidirectional_score = bool(bidirectional_score)
    camera.temporal_motion = bool(temporal_motion)
    camera.evidence_version += 1
    camera.evidence_anchor_version = getattr(previous, 'evidence_version', 0)
    camera.evidence_flow_available = flow_pair is not None
    camera.evidence_available_frame = int(available_frame) if available_frame is not None else None
    camera.evidence_current_pose = tcw(camera, camera.u_static_mask.device).detach().clone()
    camera.evidence_anchor_pose = tcw(previous, camera.u_static_mask.device).detach().clone()
    if flow_pair is None:
        camera.nonrigid_evidence = torch.zeros_like(camera.u_static_mask, dtype=torch.uint8)
        camera.rigid_streak.zero_()
        camera.motion_protected.zero_()
    else:
        forward, backward = (x.to(camera.u_static_mask.device) for x in flow_pair)
        current = torch.as_tensor(camera.depth, device=camera.u_static_mask.device).float()
        prior = torch.as_tensor(previous.depth, device=camera.u_static_mask.device).float()
        camera.nonrigid_evidence = classify_nonrigid(current, prior, forward, backward, camera, previous)
    if temporal_motion and flow_pair is not None:
        camera.motion_protected = temporal_motion_support(camera.nonrigid_evidence, previous.motion_protected, backward)
        camera.motion_mask = camera.u_static_mask & ~camera.motion_protected
    elif bidirectional_score and flow_pair is not None:
        camera.motion_mask, camera.rigid_streak, camera.motion_protected = temporal_bidirectional_score(
            camera.u_static_mask, camera.nonrigid_evidence, previous.rigid_streak,
            previous.motion_protected, backward, camera.u_known_mask)
    else:
        camera.motion_mask = effective_static(camera.u_static_mask, camera.nonrigid_evidence)
    return {'unknown': int((camera.nonrigid_evidence == 0).sum()),
            'reliable_rigid': int((camera.nonrigid_evidence == 1).sum()),
            'nonrigid': int((camera.nonrigid_evidence == 2).sum()),
            'promoted': int((camera.u_static_mask & (camera.nonrigid_evidence == 2)).sum()),
            'demoted': int((~camera.u_static_mask & camera.motion_mask).sum())}


def clear_camera_evidence(camera, available_frame):
    """Discard stale evidence when an anchor or cached pair is unavailable."""
    camera.evidence_flow_available = False
    camera.evidence_version += 1
    camera.evidence_anchor_version = None
    camera.nonrigid_evidence = torch.zeros_like(camera.u_static_mask, dtype=torch.uint8)
    camera.rigid_streak.zero_()
    camera.motion_protected.zero_()
    camera.motion_mask = camera.u_static_mask.clone()
    camera.evidence_available_frame = int(available_frame) if available_frame is not None else None
    camera.evidence_current_pose = None
    camera.evidence_anchor_pose = None
