"""Flow4D RGB-D and rendered-flow objectives, with measured-depth validity.

Ported formulas: utils/slam_utils.py:get_loss_mapping_rgbd and
utils/slam_backend.py:BackEnd.map in Flow4DGS-SLAM @ecb4e94.
Masks multiply residuals before the full-image mean, as in the reference.
"""
import torch


def mapping_terms(image, depth, rgb, measured, candidate, *, emphasize=False,
                  alpha=.9, rgb_boundary=.01):
    rgb_valid = torch.isfinite(rgb).all(0) & (rgb.sum(0) > rgb_boundary)
    depth_valid = torch.isfinite(measured) & (measured > .01) & (measured < 10000.)
    weight = 1.+candidate.to(image.dtype) if emphasize else torch.ones_like(measured)
    rgb_residual = torch.where(rgb_valid[None], (image-rgb.nan_to_num()).abs(), 0.)
    depth_residual = torch.where(depth_valid, (depth.reshape_as(measured)-measured.nan_to_num()).abs(), 0.)
    return {'rgb_loss': alpha*(rgb_residual*weight).mean(),
            'depth_loss': (1-alpha)*(depth_residual*weight).mean()}


def flow_term(predicted_ndc, observed_pixels, mask):
    h, w = observed_pixels.shape[-2:]
    scale = observed_pixels.new_tensor([2./w, 2./h])[:, None, None]
    residual = (predicted_ndc-observed_pixels.nan_to_num()*scale).abs()
    return torch.where(mask[None], residual, 0.).mean()
