"""Held-out mapping-input evaluation with an explicit temporal interpolation rule."""
import bisect
import json
from pathlib import Path

import numpy as np
import torch

from ..mapping.photometric import observed_image, masked_psnr
from .run_report import mapping_trajectory
from .trajectory import frame_ids as checked_frame_ids
from .trajectory import validate_poses


def validation_frames(count, training, pose_ids, selected=None):
    """Freeze common unseen inputs without silently dropping missing cameras."""
    training = set(training)
    pose_ids = checked_frame_ids(pose_ids)
    frames = list(checked_frame_ids(selected)) if selected is not None else [
        frame for frame in range(count) if frame not in training]
    if (not frames or any(frame < 0 or frame >= count or frame in training for frame in frames)
            or not set(frames).issubset(set(pose_ids))):
        raise ValueError('validation requires non-training input IDs and a pose for every selected frame')
    return [int(frame) for frame in frames]


def temporal_weights(frame, keyframes):
    if not keyframes or any(b<=a for a,b in zip(keyframes,keyframes[1:])):
        raise ValueError('temporal nodes must be nonempty and strictly increasing')
    index = bisect.bisect_left(keyframes,frame)
    if index<len(keyframes) and keyframes[index]==frame:
        return index,index,0.
    if index==0:
        return 0,0,0.
    if index==len(keyframes):
        return index-1,index-1,0.
    previous = index-1
    weight = (frame-keyframes[previous])/(keyframes[index]-keyframes[previous])
    return previous,index,float(weight)


def depth_coverage(depth, opacity):
    valid = torch.isfinite(depth)&(depth>.01)
    count = int(valid.sum())
    if not count:
        return 0,None,None
    covered = opacity[valid]
    return count,float(covered.mean()),float((covered>=.5).float().mean())


@torch.no_grad()
def evaluate_heldout(backend, reader, pose_ids, poses, output, *, save_images=False, frame_ids=None,
                     pose_provenance='offline-filled DROID poses'):
    from PIL import Image
    from src.utils.camera_utils import Camera
    from ..mapping.flow4d_mapper import projection_for_dataset
    from ..mapping.reference.renderer import render
    from ..mapping.reference.loss_utils import ssim

    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    pose_ids,poses = checked_frame_ids(pose_ids),validate_poses(poses)
    if len(pose_ids)!=len(poses):
        raise ValueError('pose IDs and camera matrices must have equal lengths')
    lookup = {int(frame):pose for frame,pose in zip(pose_ids,poses)}
    nodes = backend.gaussians.kf_list
    frames = validation_frames(len(reader),nodes,pose_ids,frame_ids)
    records = []
    with torch.cuda.device(backend.device):
        projection = projection_for_dataset(reader).to(backend.device)
        for frame in frames:
            _,rgb,depth,_ = reader[frame]
            rgb,depth = rgb.squeeze(0).to(backend.device),depth.to(backend.device)
            w2c = torch.as_tensor(np.linalg.inv(lookup[frame]),device=backend.device,dtype=torch.float32)
            view = Camera(frame,rgb,depth.cpu().numpy(),w2c,projection,
                          reader.fx,reader.fy,reader.cx,reader.cy,reader.fovx,reader.fovy,
                          reader.H_out,reader.W_out,device=backend.device)
            view.update_RT(w2c[:3,:3],w2c[:3,3])
            # Camera factory needs a mask, but joint rendering never consumes it.
            camera = backend._camera(frame,view,rgb,depth,torch.zeros_like(depth))
            left,right,weight = temporal_weights(frame,nodes)
            a,b = backend.viewpoints[nodes[left]],backend.viewpoints[nodes[right]]
            camera.exposure_a = (1-weight)*a.exposure_a+weight*b.exposure_a
            camera.exposure_b = (1-weight)*a.exposure_b+weight*b.exposure_b
            offset = (1-weight)*backend.gaussians._delta_xyz[left]+weight*backend.gaussians._delta_xyz[right]
            package = render(camera,backend.gaussians,backend.pipeline_params,backend.background,dx=offset,ds=0,dr=0)
            raw = package['render'].clamp(0,1)
            image = observed_image(package['render'],camera,refined=backend.refinement_completed,
                                   refine_exposure=backend.refine_exposure).clamp(0,1)
            valid = torch.isfinite(depth)&(depth>.01)
            mask = (rgb>0)&valid[None]
            expected = package['depth'][0]/package['opacity'][0].clamp_min(1e-6)
            valid_count,mean_opacity,opacity_fraction = depth_coverage(depth,package['opacity'][0])
            records.append({'frame_id':frame,'left_node':nodes[left],'right_node':nodes[right],
                            'time_weight':weight,'valid_depth_pixels':valid_count,
                            'mean_opacity_valid_depth':mean_opacity,'opacity_ge_0_5_fraction_valid_depth':opacity_fraction,
                            'psnr_raw':masked_psnr(raw,rgb,mask),
                            'psnr_observed':masked_psnr(image,rgb,mask),
                            'psnr_observed_full':masked_psnr(image,rgb),'ssim_observed':float(ssim(image,rgb)),
                            'depth_l1_raw':float((package['depth'][0][valid]-depth[valid]).abs().mean()) if bool(valid.any()) else None,
                            'depth_l1_expected':float((expected[valid]-depth[valid]).abs().mean()) if bool(valid.any()) else None})
            if save_images:
                Image.fromarray((image.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(output/f'{frame:06d}_observed.png')
    keys = ['psnr_raw','psnr_observed','psnr_observed_full','ssim_observed','depth_l1_raw','depth_l1_expected',
            'mean_opacity_valid_depth','opacity_ge_0_5_fraction_valid_depth']
    mean = {}
    for key in keys:
        values = [record[key] for record in records if record[key] is not None]
        mean[key] = sum(values)/len(values) if values else None
    report = {'protocol':'Held-out Gaussian-mapping inputs; estimated cameras; no fitting during evaluation',
              'pose_provenance':pose_provenance,
              'interpolation':'linear offsets, log-gain and bias; endpoint hold; continuous '+backend.options.get('temporal_model','gmm'),
              'training_frame_ids':nodes,'frames':records,'mean':mean}
    report.update(mapping_trajectory(frames,np.asarray([lookup[frame] for frame in frames]),reader.poses))
    (output/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report
