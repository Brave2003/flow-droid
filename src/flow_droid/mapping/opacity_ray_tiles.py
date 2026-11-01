"""Batch geometry and empty-tile rejection without per-row CUDA synchronization."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def prepare_tiles(means, factors, reliable, *, fx, fy, cx, cy, near):
    """Return clipped camera-AABB footprints and stable inverse covariances.

    The box encloses the complete projected 3-sigma ellipsoid. An empty reliable
    background box cannot produce any admissible negative ray. Invalid and
    near-plane-crossing ellipsoids remain unknown, as in the scalar path.
    """
    means, factors = means.double(), factors.double()
    h, w = reliable.shape
    extent = 3 * factors.square().sum(-1).sqrt()
    low, high = means - extent, means + extent
    finite = torch.isfinite(low).all(-1) & torch.isfinite(high).all(-1)
    numeric = finite & (low[:, 2] > near)
    z0 = torch.where(numeric, low[:, 2], torch.ones_like(low[:, 2]))
    z1 = torch.where(numeric, high[:, 2], torch.ones_like(high[:, 2]))
    xr = torch.stack((low[:, 0]/z0, low[:, 0]/z1, high[:, 0]/z0, high[:, 0]/z1), -1)
    yr = torch.stack((low[:, 1]/z0, low[:, 1]/z1, high[:, 1]/z0, high[:, 1]/z1), -1)
    raw = torch.stack(((fx*xr.min(-1).values+cx).floor(),
                       (fx*xr.max(-1).values+cx).ceil(),
                       (fy*yr.min(-1).values+cy).floor(),
                       (fy*yr.max(-1).values+cy).ceil()), -1)
    raw = torch.nan_to_num(raw, nan=0., posinf=2.**30, neginf=-2.**30).clamp(-2.**30, 2.**30).long()
    x0, x1, y0, y1 = raw.unbind(-1)
    x0, x1, y0, y1 = x0.clamp_min(0), x1.clamp_max(w-1), y0.clamp_min(0), y1.clamp_max(h-1)
    boxes = torch.stack((x0, x1, y0, y1), -1)
    intersects = numeric & (x0 <= x1) & (y0 <= y1)
    integral = F.pad(reliable.long().cumsum(0).cumsum(1), (1,0,1,0))
    xa, xb = x0.clamp(0,w), (x1+1).clamp(0,w)
    ya, yb = y0.clamp(0,h), (y1+1).clamp(0,h)
    support = integral[yb,xb] - integral[ya,xb] - integral[yb,xa] + integral[ya,xa]
    covariance = factors @ factors.transpose(-1,-2)
    eye = torch.eye(3,device=means.device,dtype=torch.float64).expand_as(covariance)
    covariance = torch.where(numeric[:,None,None], covariance, eye)
    chol, info = torch.linalg.cholesky_ex(covariance)
    numeric &= info == 0
    chol = torch.where(numeric[:,None,None], chol, eye)
    inverse = torch.cholesky_inverse(chol)
    numeric &= torch.isfinite(inverse).all(-1).all(-1)
    usable = intersects & numeric & (support > 0)
    return {'boxes':boxes.cpu(), 'usable':usable.cpu(), 'numeric':numeric.cpu(),
            'inverse':inverse}


def ray_front_inverse(rays, mean, inverse, measured_depth, *, margin=.05, near=.01):
    """Same conditional 3-sigma ray test with a precomputed stable inverse."""
    rays, mean, inverse, measured_depth = (x.double() for x in (rays,mean,inverse,measured_depth))
    q = torch.einsum('...i,ij,...j->...', rays,inverse,rays)
    dot = torch.einsum('...i,ij,j->...', rays,inverse,mean)
    center = dot/q
    radius2 = 9. - (mean @ inverse @ mean - dot.square()/q)
    half = (radius2/q).clamp_min(0).sqrt()
    return (torch.isfinite(center) & torch.isfinite(half) & torch.isfinite(measured_depth)
            & (q > 0) & (radius2 >= 0) & (center-half > near)
            & (center+half+margin < measured_depth))
