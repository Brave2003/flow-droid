"""Flow4DGS mapping loss functions; see SOURCE.md."""
import torch
import numpy as np
from ..nonrigid_evidence import motion_static, motion_dynamic, motion_known


def motion_bce(prediction, viewpoint, weight=None):
    target = motion_dynamic(viewpoint).unsqueeze(0).to(prediction.dtype)
    if getattr(viewpoint, 'temporal_motion', False) or getattr(viewpoint, 'uncertainty_only', False):
        valid = motion_known(viewpoint).unsqueeze(0).to(prediction.dtype)
        weight = valid if weight is None else weight * valid
    return torch.nn.functional.binary_cross_entropy(prediction, target, weight=weight)


def geometry_depth(config, depth, opacity):
    if config['Training'].get('geometry_depth','accumulated')=='expected':
        return depth/opacity.clamp_min(1e-6)
    return depth

def get_loss_mapping(config, image, depth, viewpoint, opacity, initialization=False, alpha=None, rm_dynamic=False, mask=None, dynamic=False, split=False):
    depth = geometry_depth(config,depth,opacity)
    if initialization:
        image_ab = image
    else:
        image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    if config["Training"]["monocular"]:
        return get_loss_mapping_rgb(config, image_ab, depth, viewpoint)
    return get_loss_mapping_rgbd(config, image_ab, depth, viewpoint, alpha=alpha, rm_dynamic=rm_dynamic, mask=mask, dynamic=dynamic, split=split)

def get_loss_mapping_rgb(config, image, depth, viewpoint):
    from ..photometric import camera_image
    gt_image = camera_image(viewpoint,image.device)
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]

    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)
    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)

    return l1_rgb.mean()

def get_loss_mapping_rgbd(config, image, depth, viewpoint, alpha=None, rm_dynamic=False, mask=None, dynamic=False, split=False):
    if alpha is None:
        alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]

    from ..photometric import camera_image
    gt_image = camera_image(viewpoint,image.device)

    gt_depth = torch.from_numpy(viewpoint.depth).to(
        dtype=torch.float32, device=image.device
    )[None]
    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*depth.shape)
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    depth_pixel_mask *= (gt_depth < 10000.).view(*depth.shape)

    if viewpoint.motion_mask is not None and rm_dynamic:  # and viewpoint.uid>0:
        rgb_pixel_mask = motion_static(viewpoint).view(*depth.shape) * rgb_pixel_mask
        depth_pixel_mask = motion_static(viewpoint).view(*depth.shape) * depth_pixel_mask
    if mask is not None and rm_dynamic:
        rgb_pixel_mask = mask.view(*depth.shape) * rgb_pixel_mask
        depth_pixel_mask = mask.view(*depth.shape) * depth_pixel_mask

    if split:
        motion_mask = motion_static(viewpoint).view(*depth.shape)
        dynamic_mask = motion_dynamic(viewpoint).view(*depth.shape)
        l1_static = alpha * torch.abs(motion_mask * rgb_pixel_mask*image-motion_mask * rgb_pixel_mask*gt_image).mean()
        l1_static += (1-alpha) * torch.abs(motion_mask * depth_pixel_mask*depth-motion_mask * depth_pixel_mask*gt_depth).mean()

        l1_dynamic = alpha * torch.abs(dynamic_mask * rgb_pixel_mask*image-dynamic_mask * rgb_pixel_mask*gt_image).mean()
        l1_dynamic += (1-alpha) * torch.abs(dynamic_mask * depth_pixel_mask*depth-dynamic_mask * depth_pixel_mask*gt_depth).mean()
        if dynamic:
            return l1_static, 2*l1_dynamic
        else:
            return l1_static, l1_dynamic

    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)

    # print("image", image.shape, "rgb_pixel_mask", rgb_pixel_mask.shape, "gt_image", gt_image.shape)
    # print("depth", depth.shape, "depth_pixel_mask", depth_pixel_mask.shape, "gt_depth", gt_depth.shape)

    if False:
        image_np = image.detach().cpu().permute(1, 2, 0).numpy()
        image_np = image_np.clip(0.0, 1.0)
        # Scale to [0, 255] and convert to uint8
        image_np = (image_np * 255.0).astype("uint8")

        # ---------- Save Depth ----------
        depth_np = depth.detach().cpu().squeeze().numpy()
        depth_viz = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)

        # Convert pixel mask to numpy
        mask_np = rgb_pixel_mask.detach().cpu().squeeze().numpy()  # shape: [H, W]

        # Setup figure
        fig, axes = plt.subplots(1, 3, figsize=(10, 4))
        axes[0].imshow(image_np)
        axes[0].set_title("Rendered RGB")
        axes[0].axis("off")

        axes[1].imshow(depth_viz, cmap='plasma')
        axes[1].set_title("Rendered Depth")
        axes[1].axis("off")

        # RGB pixel mask (binary mask)
        axes[2].imshow(mask_np, cmap='gray')
        axes[2].set_title("RGB Pixel Mask")
        axes[2].axis("off")

        plt.tight_layout()
        viewpoint_id = viewpoint.uid
        # Save final image
        output_dir = os.path.join(config["Results"]["save_dir"], "mapping")
        os.makedirs(output_dir, exist_ok=True)

        viewpoint_id = viewpoint.uid
        save_path = os.path.join(output_dir, f"mapping_{viewpoint_id}_loss.png")
        plt.savefig(save_path)
        plt.close()
    ######
    if dynamic:
        dynamic_mask = motion_dynamic(viewpoint).view(*depth.shape).detach()
        if mask is not None:
            #l1_depth[(~viewpoint.motion_mask.view(*depth.shape)) | (~mask.view(*depth.shape))] *= 5
            #l1_rgb[((~viewpoint.motion_mask.view(*depth.shape)) | (~mask.view(*depth.shape))).repeat(3, 1, 1)] *= 5
            emphasis = (mask.view(*depth.shape).bool().detach() | dynamic_mask) & motion_known(viewpoint).view(*depth.shape)
            l1_depth[emphasis] *= 2
            l1_rgb[emphasis.repeat(3, 1, 1)] *= 2
            #l1_rgb[((~viewpoint.motion_mask.view(*depth.shape)) | (mask.view(*depth.shape))).repeat(3, 1, 1)] *= 3
        else:
            l1_depth[dynamic_mask] *= 2
            l1_rgb[dynamic_mask.repeat(3, 1, 1)] *= 2
    ######

    loss = alpha * l1_rgb.mean() + (1 - alpha) * l1_depth.mean()
    weight = float(config['Training'].get('online_dssim_weight',0.))
    if weight:
        from .loss_utils import ssim
        # Reuse this RGB-D render and its exposure correction. Mask before local
        # statistics so excluded pixels receive no photometric gradients.
        support = rgb_pixel_mask.to(image.dtype)
        loss = loss + alpha*weight*(1-ssim(image*support,gt_image*support))
    return loss
