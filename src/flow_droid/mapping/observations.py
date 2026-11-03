"""Offline observation sampling; never supplies poses to the live tracker."""
import torch
import torch.nn.functional as F

from ..evaluation.trajectory import frame_ids


def observation_ids(count, keyframes, stride):
    nodes=frame_ids(keyframes).tolist()
    if (count<1 or stride<1 or not nodes or nodes[0]!=0 or nodes[-1]>=count
            or any(b<=a for a,b in zip(nodes,nodes[1:]))):
        raise ValueError('require ordered source nodes from zero and a positive observation stride')
    return sorted(set(nodes)|set(range(1,count,stride)))


@torch.no_grad()
def warp_uncertainty(previous, current_to_previous, *, preserve_unknown=False):
    """Backward RGB flow samples the past U, with no new semantic predictor."""
    h,w=current_to_previous.shape[-2:]
    if current_to_previous.shape!=(2,h,w) or min(h,w)<2:
        raise ValueError('flow must have shape 2 x H x W with H,W >= 2')
    u=F.interpolate(previous[None,None].to(current_to_previous),(h,w),
                    mode='bilinear',align_corners=False)
    y,x=torch.meshgrid(torch.arange(h,device=u.device),torch.arange(w,device=u.device),indexing='ij')
    grid=torch.stack((2*(x+current_to_previous[0])/(w-1)-1,
                      2*(y+current_to_previous[1])/(h-1)-1),-1)
    result = F.grid_sample(u,grid[None],align_corners=True,padding_mode='border')[0,0]
    if preserve_unknown:
        valid = (torch.isfinite(current_to_previous).all(0) & (grid[..., 0] >= -1)
                 & (grid[..., 0] <= 1) & (grid[..., 1] >= -1) & (grid[..., 1] <= 1))
        result = result.masked_fill(~valid, float('nan'))
    return result
