"""Original Flow4DGS mapping routines, without its frontend/process shell.

See SOURCE.md for the pinned source and the explicit integration patches.
"""
import os
import json
import math
import time
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from tqdm import tqdm
from scipy import ndimage as ndi
from pytorch3d.ops import knn_points
from .renderer import render, render_flow
from .mapping_loss import get_loss_mapping, geometry_depth, motion_bce
from ..nonrigid_evidence import motion_static, motion_dynamic, motion_known
from .loss_utils import l1_loss, ssim, gradient_loss_flow, prepare_dense_flow
from ..efficiency import rotating_views, budget_exhausted
from ..dynamic_view_allocation import (CausalPriority, choose_window_indices,
                                       direction_stats, pair_score)
from src.utils.pose_utils import update_pose


def Log(message, tag=None):
    print(f"[Flow4D{':' + tag if tag else ''}] {message}", flush=True)


class ReferenceMapping:
    def initialize_map(self, cur_frame_idx, viewpoint):

        for mapping_iteration in range(self.init_itr_num):  # self.init_itr_num
            self.iteration_count += 1
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background,
                differentiable_opacity=self.config['Training'].get('geometry_depth')=='expected',
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            loss_init = get_loss_mapping(
                self.config, image, depth, viewpoint, opacity, initialization=True, rm_dynamic=not (self.dystart==cur_frame_idx)
            )
            loss_init.backward()


            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )

                if self.iteration_count == self.init_gaussian_reset or (
                    self.iteration_count == self.opt_params.densify_from_iter
                ):
                    self.gaussians.reset_opacity()

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)

        self.occ_aware_visibility[cur_frame_idx] = (n_touched > 0).long()
        Log("Initialized map", tag="Backend")

        return render_pkg

    def find_closest_keyframe(self, uid):
        keys = [key for key in self.viewpoints if key < uid]
        if not keys:
            return None
        closest_key = max(keys)
        return closest_key

    def map(self, current_window, prune=False, iters=1, dynamic_network=False, dynamic_render=False, rm_initdy=False):
        if len(current_window) == 0:
            return
        options=getattr(self,'options',{})
        view_limit=int(options.get('view_limit',0))
        if prune and view_limit:
            raise ValueError('visibility pruning requires full-window observations')
        mapping_started=time.perf_counter()
        dense_dynamic_completed=False
        priority = CausalPriority() if options.get('dynamic_view_priority', False) else None
        predecessors = {uid: self.find_closest_keyframe(uid) for uid in current_window} if priority else {}
        priority_inputs = {}

        def priority_depth(camera, shape, device, dtype):
            key = ('depth', camera.uid, tuple(shape), device)
            if key not in priority_inputs:
                value = torch.from_numpy(camera.depth).to(device, dtype=dtype)
                if tuple(value.shape) != tuple(shape):
                    value = F.interpolate(value[None, None], shape, mode='nearest')[0, 0]
                priority_inputs[key] = value
            return priority_inputs[key]

        def priority_mask(camera, shape, device):
            key = ('mask', camera.uid, tuple(shape), device)
            if key not in priority_inputs:
                value = motion_dynamic(camera).to(device)
                if tuple(value.shape) != tuple(shape):
                    value = F.interpolate(value[None, None].float(), shape,
                                          mode='nearest')[0, 0].bool()
                priority_inputs[key] = value
            return priority_inputs[key]
        #
        key_opt = list(current_window)  # selected once by the integration adapter

        self.viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in key_opt]
        random_viewpoint_stack = []
        frames_to_optimize = self.config["Training"]["pose_window"]
        current_window_set = set(key_opt)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx in current_window_set:
                continue
            random_viewpoint_stack.append(viewpoint)
        flow_weights = self.config["Training"]["flow_loss"]
        delta = self.config["Training"]["delta"] if "delta" in self.config["Training"] else 5


        motion_start = {}
        rgb_start = {}
        output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
        if self.save_results:
            os.makedirs(output_dir, exist_ok=True)
        first_uid = self.viewpoint_stack[0].uid




        for i in range(iters):
            sparse_flow=self.sparse_flow_active(i) if hasattr(self,'sparse_flow_active') else False
            if getattr(self,'persistent_exposure',False):
                self.keyframe_optimizers.zero_grad(set_to_none=True)
            if (self.dynamic_model == 'mlp' and (i>iters//2)) or (self.dynamic_model == 'offset' and iters>1):
                self.iteration_count += 1
            loss_network = 0
            self.last_sent += 1
            dygs_scaling = 0
            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            keyframes_opt = []

            flag = i < iters/2
            static_stage = self.sd and flag


            start_time = time.time()

            if i < iters/2:
                dynamic = True
                flow_weights = self.config["Training"]["flow_loss"]
            else:
                dynamic = False
                flow_weights = self.config["Training"]["flow_loss_fine"] if "flow_loss_fine" in self.config["Training"] else self.config["Training"]["flow_loss"]

            baseline_views = rotating_views(list(range(len(current_window))),i,view_limit)
            priority_started = time.perf_counter() if priority is not None else 0
            selected_views = choose_window_indices(
                priority, i, current_window, baseline_views, predecessors,
                getattr(self, 'flow_cache', {}),
            )
            if priority is not None and self.work_stats and 34 <= i <= 49:
                self.work_stats.counts['dynamic_priority_attempts'] += 1
                self.work_stats.counts['dynamic_priority_replacements'] += int(selected_views != baseline_views)
                if i == 34:
                    self.work_stats.counts['dynamic_priority_supported_views'] += sum(
                        math.isfinite(value) for value in priority.scores.values())
                self.work_stats.counts['dynamic_priority_selection_seconds'] += time.perf_counter() - priority_started
            for cam_idx in selected_views:
                viewpoint = self.viewpoint_stack[cam_idx]
                keyframes_opt.append(viewpoint)
                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input,
                                                        iteration=0, feature=None,
                                                        motion_mask=self.gaussians.motion_mask,
                                                        camera_center=viewpoint.camera_center,
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    elif dynamic_render and self.gaussians.deform_init:
                        with torch.no_grad():
                            time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                            N = time_input.shape[0]
                            ast_noise = torch.randn(1, 1, device=time_input.device).expand(N, -1) * self.gaussians.time_interval * self.gaussians.smooth_term(self.iteration_count)
                            d_values = self.gaussians.deform.step(self.gaussians.get_xyz.detach(), time_input+ast_noise,
                                                            iteration=0, feature=None,
                                                            motion_mask=self.gaussians.motion_mask,
                                                            camera_center=viewpoint.camera_center,
                                                            time_interval=self.gaussians.time_interval)
                            dxyz = d_values['d_xyz'].detach()
                            d_rot, d_scale = d_values['d_rotation'].detach(), d_values['d_scaling'].detach()
                            if d_values['d_opacity'] is not None:
                                d_opac=d_values['d_opacity'].detach()
                            else:
                                d_opac =None
                            if d_values["d_color"] is not None:
                                d_color = d_values["d_color"].detach()
                            else:
                                d_color=None
                    else:
                        dxyz = 0
                        d_rot, d_scale, d_opac, d_color = None, 0, None, None
                    dygs_scaling += d_scale

                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None



                render_pkg = render(
                    viewpoint,
                    self.gaussians,
                    self.pipeline_params,
                    self.background,
                    differentiable_opacity=self.config['Training'].get('geometry_depth')=='expected',
                    dynamic=False,
                    dx=dxyz,
                    ds=d_scale,
                    dr=d_rot,
                    do=d_opac,
                    dc=d_color,
                )

                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )

                use_mask_loss = False

                if (getattr(self,'sparse_geometry',None) is not None or getattr(self,'deformation_prior',None) is not None):
                    loss_mapping+=self.geometry_loss(viewpoint,dxyz)
                if hasattr(self,'observe_contribution'):
                    self.observe_contribution(viewpoint,render_pkg,dxyz,i)

                if (not static_stage) and 'mask_loss' in self.config['Training'] and self.config["Training"]["mask_loss"] > 0:
                    use_mask_loss = True
                    render_pkg_dygs = render(
                        viewpoint,
                        self.gaussians,
                        self.pipeline_params,
                        torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"),
                        dynamic=False,
                        dx=dxyz,
                        ds=d_scale,
                        dr=d_rot,
                        do=d_opac,
                        dc=d_color,
                        mask=(self.gaussians.dygs==True),
                        render_mask=True,
                    )

                    mask_loss = motion_bce(render_pkg_dygs["render"][0:1, :, :], viewpoint)


                    loss_mapping = loss_mapping + self.config["Training"]["mask_loss"] * mask_loss


                # print(f"Mapping {viewpoint.uid} with {viewpoint.original_image.shape} image, {viewspace_point_tensor.shape} points, {visibility_filter.sum()} visible points, depth: {depth.mean().item():.3f}")
                # Extract from render_pkg
                image = render_pkg["render"]  # torch.Size([3, H, W]), assumed in [0, 1]
                depth = render_pkg["depth"]   # torch.Size([1, H, W]) or [H, W]
                viewpoint_id = viewpoint.uid  # int or str

                if i==0 and self.save_results:
                    rgb_start[cam_idx] = image.detach().cpu()

                if iters-1 == i and self.save_results and iters>1:
                    #---------- Save RGB ----------
                    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
                    image_np = image_np.clip(0.0, 1.0)
                    # Scale to [0, 255] and convert to uint8
                    image_np = (image_np * 255.0).astype("uint8")

                    image_start_np = rgb_start[cam_idx].permute(1, 2, 0).numpy()
                    image_start_np = image_start_np.clip(0.0, 1.0)
                    # Scale to [0, 255] and convert to uint8
                    image_start_np = (image_start_np * 255.0).astype("uint8")

                    image_gt_np = viewpoint.original_image.cpu().permute(1, 2, 0).numpy()
                    image_gt_np = (image_gt_np * 255.0).astype("uint8")

                    # ---------- Save Depth ----------
                    depth_np = depth.detach().cpu().squeeze().numpy()
                    depth_viz = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
                    # Setup figure
                    fig, axes = plt.subplots(1, 3+use_mask_loss, figsize=(20, 6))

                    axes[0].imshow(image_start_np)
                    # axes[0].imshow(opacity_np_dygs, cmap='viridis', vmin=0, vmax=1, origin='upper')
                    axes[0].set_title("Rendered RGB Start")
                    axes[0].axis("off")

                    axes[1].imshow(image_np)
                    axes[1].set_title("Rendered RGB")
                    axes[1].axis("off")

                    axes[2].imshow(image_gt_np, cmap='plasma')
                    axes[2].set_title("GT RGB")
                    axes[2].axis("off")

                    if use_mask_loss:
                        opacity_np_dygs = render_pkg_dygs["render"][0, :, :].detach().cpu().squeeze(0).numpy()
                        axes[3].imshow(opacity_np_dygs, cmap='viridis', vmin=0, vmax=1, origin='upper')
                        axes[3].set_title("Rendered Dynamic Mask")
                        axes[3].axis("off")


                    plt.tight_layout()

                    if cam_idx == 0:
                        post = '_start'
                    else:
                        post = f'_{max(current_window)}'

                    viewpoint_id = viewpoint.uid
                    save_path = os.path.join(output_dir, f"mapping_{viewpoint_id}_loss{post}.png")
                    plt.savefig(save_path)
                    plt.close()

                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None

                if sparse_flow and flow_weights>0 and dynamic_network=='offset' and not static_stage:
                    loss_mapping+=flow_weights*self.sparse_flow_loss(viewpoint)
                if (not sparse_flow) and (flow_weights > 0) and ((dynamic_network == 'mlp' and self.gaussians.deform_init) or (dynamic_network == 'offset' and (not static_stage))):
                    flow_start_time = time.time()
                    closest_keyframe = self.find_closest_keyframe(viewpoint.uid)
                    if closest_keyframe is not None:
                        flow, flow_back = viewpoint.generate_flow(viewpoint.original_image, self.viewpoints[closest_keyframe].original_image, ds=self.flow_ds)
                        if self.dynamic_model == 'mlp':
                            time_input = self.gaussians.deform.deform.expand_time(self.viewpoints[closest_keyframe].fid)
                            N = time_input.shape[0]
                            d_value2 = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input,
                                                            iteration=0, feature=None,
                                                            motion_mask=self.gaussians.motion_mask,
                                                            camera_center=self.viewpoints[closest_keyframe].camera_center,
                                                            time_interval=self.gaussians.time_interval)
                            d_xyz2 = d_value2["d_xyz"]
                        elif self.dynamic_model == 'offset':
                            d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                            d_rot2 = 0
                            d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}

                        ## backward flow
                        render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                  ds=self.flow_ds)
                        coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)


                        # using motion_mask
                        dynamic_mask = motion_dynamic(viewpoint).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()

                        if self.flow_ds > 1:
                            dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                        supervised_flow, dynamic_mask = prepare_dense_flow(flow_back, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                        if self.dynamic_model == 'mlp':
                            loss_network += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor1to2_motion*dynamic_mask)
                        else:
                            loss_mapping += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor1to2_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(supervised_flow, coor1to2_motion, mask=dynamic_mask)
                            flow_grad_weight = self.config["Training"]["flow_grad_loss"]
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_grad_weight*flow_grad_loss
                            else:
                                loss_mapping += flow_grad_weight*flow_grad_loss


                        ## forward flow
                        render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                      ds=self.flow_ds)
                        coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                        if priority is not None and self.flow_ds == 1 and 25 <= i <= 33:
                            priority_started = time.perf_counter()
                            shape = coor1to2_motion.shape[:2]
                            current_depth = priority_depth(
                                viewpoint, shape, coor1to2_motion.device,
                                coor1to2_motion.dtype)
                            previous_view = self.viewpoints[closest_keyframe]
                            previous_depth = priority_depth(
                                previous_view, shape, coor1to2_motion.device,
                                coor1to2_motion.dtype)
                            current_dynamic = priority_mask(
                                viewpoint, shape, coor1to2_motion.device)
                            previous_dynamic = priority_mask(
                                previous_view, shape, coor1to2_motion.device)
                            forward_stats = direction_stats(
                                coor1to2_motion, flow_back, flow,
                                current_depth, previous_depth, current_dynamic)
                            backward_stats = direction_stats(
                                coor2to1_motion, flow, flow_back,
                                previous_depth, current_depth, previous_dynamic)
                            score = pair_score(forward_stats, backward_stats)
                            priority.observe(i, viewpoint.uid, score)
                            if self.work_stats:
                                self.work_stats.counts['dynamic_priority_views'] += 1
                                self.work_stats.counts[f'dynamic_priority_views_iter_{i}'] += 1
                                self.work_stats.counts['dynamic_priority_scoring_enqueue_seconds'] += time.perf_counter() - priority_started
                        # using motion_mask
                        dynamic_mask = motion_dynamic(self.viewpoints[closest_keyframe]).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()

                        if self.flow_ds > 1:
                            dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()


                        supervised_flow, dynamic_mask = prepare_dense_flow(flow, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                        if self.dynamic_model == 'mlp':
                            loss_network += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor2to1_motion*dynamic_mask)
                        else:
                            loss_mapping += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor2to1_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(supervised_flow, coor2to1_motion, mask=dynamic_mask)
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_grad_weight*flow_grad_loss
                            else:
                                loss_mapping += flow_grad_weight*flow_grad_loss


                        if i==(0+self.sd*iters//2) and self.save_results:
                            motion_start[cam_idx] = coor2to1_motion.clone().detach()
                        if i==iters-1 and iters>1 and self.save_results:
                            if cam_idx == 0:
                                viewpoint.save_flow(motion_start[cam_idx], coor2to1_motion, gt=flow, save_path=os.path.join(output_dir, f"mapping_{viewpoint.uid}_flow_start.png"))
                            else:
                                viewpoint.save_flow(motion_start[cam_idx], coor2to1_motion, gt=flow, save_path=os.path.join(output_dir, f"mapping_{viewpoint.uid}_flow_{max(current_window)}.png"))
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), dynamic=dynamic
                    )

                else:
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render),
                    )
                if dynamic_network and self.gaussians.deform_init and (self.dynamic_model == 'mlp'):
                    loss_network += 1e-3 * self.gaussians.deform.deform.arap_loss(t=viewpoint.fid, delta_t=delta*self.gaussians.time_interval, t_samp_num=4)
                    loss_network += 1e-3 * self.gaussians.deform.deform.elastic_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)


                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)
                n_touched_acm.append(n_touched)


            random_views = torch.randperm(len(random_viewpoint_stack))[:int(options.get('history_views',2))]
            random_uids = [random_viewpoint_stack[rv].uid for rv in random_views]

            for cam_idx in random_views:
                viewpoint = random_viewpoint_stack[cam_idx]

                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input,
                                                        iteration=0, feature=None,
                                                        motion_mask=self.gaussians.motion_mask,
                                                        camera_center=viewpoint.camera_center,
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    elif dynamic_render and self.gaussians.deform_init:
                        with torch.no_grad():
                            time_input = self.gaussians.deform.deform.expand_time(viewpoint.fid)
                            N = time_input.shape[0]
                            ast_noise = torch.randn(1, 1, device=time_input.device).expand(N, -1) * self.gaussians.time_interval * self.gaussians.smooth_term(self.iteration_count)
                            d_values = self.gaussians.deform.step(self.gaussians.get_xyz.detach(), time_input+ast_noise,
                                                            iteration=0, feature=None,
                                                            motion_mask=self.gaussians.motion_mask,
                                                            camera_center=viewpoint.camera_center,
                                                            time_interval=self.gaussians.time_interval)
                            dxyz = d_values['d_xyz'].detach()
                            d_rot, d_scale = d_values['d_rotation'].detach(), d_values['d_scaling'].detach()
                            if d_values['d_opacity'] is not None:
                                d_opac=d_values['d_opacity'].detach()
                            else:
                                d_opac =None
                            if d_values["d_color"] is not None:
                                d_color = d_values["d_color"].detach()
                            else:
                                d_color=None
                    else:
                        dxyz = 0
                        d_rot, d_scale, d_opac, d_color = None, 0, None, None
                    dygs_scaling += d_scale
                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None


                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, do=d_opac, dc=d_color,
                    differentiable_opacity=self.config['Training'].get('geometry_depth')=='expected',
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )

                if rm_initdy:
                    with torch.no_grad():
                        mask = viewpoint.reproject_mask(self.dataset, self.viewpoints[0])
                else:
                    mask = None
                if (getattr(self,'sparse_geometry',None) is not None or getattr(self,'deformation_prior',None) is not None):
                    loss_mapping+=self.geometry_loss(viewpoint,dxyz)
                if sparse_flow and flow_weights>0 and not static_stage and self.dynamic_model=='offset':
                    loss_mapping+=flow_weights*self.sparse_flow_loss(viewpoint)
                if (not sparse_flow) and (flow_weights > 0) and ((not static_stage) and ((dynamic_network and self.gaussians.deform_init) or self.dynamic_model == 'offset')):
                    if dynamic or True:
                        closest_keyframe = self.find_closest_keyframe(viewpoint.uid)
                        if closest_keyframe is not None:

                            flow, flow_back = viewpoint.generate_flow(viewpoint.original_image, self.viewpoints[closest_keyframe].original_image, ds=self.flow_ds)

                            if self.dynamic_model == 'mlp':
                                time_input = self.gaussians.deform.deform.expand_time(self.viewpoints[closest_keyframe].fid)
                                N = time_input.shape[0]
                                d_value2 = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input,
                                                                iteration=0, feature=None,
                                                                motion_mask=self.gaussians.motion_mask,
                                                                camera_center=self.viewpoints[closest_keyframe].camera_center,
                                                                time_interval=self.gaussians.time_interval)
                                d_xyz2 = d_value2["d_xyz"]
                            elif self.dynamic_model == 'offset':
                                d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                                d_rot2 = 0
                                d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}
                            ## backward flow
                            render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                      ds=self.flow_ds)
                            coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)
                            # using motion_mask
                            dynamic_mask = motion_dynamic(viewpoint).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                            if self.flow_ds > 1:
                                dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                            supervised_flow, dynamic_mask = prepare_dense_flow(flow_back, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor1to2_motion*dynamic_mask)
                            else:
                                loss_mapping += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor1to2_motion*dynamic_mask)

                            ## forward flow
                            render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                          ds=self.flow_ds)
                            coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                            # using motion_mask
                            dynamic_mask = motion_dynamic(self.viewpoints[closest_keyframe]).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                            if self.flow_ds > 1:
                                dynamic_mask = F.interpolate(dynamic_mask.permute(2,0,1).unsqueeze(0).float(), scale_factor=1/self.flow_ds, mode='nearest').squeeze(0).permute(1,2,0).bool()
                            supervised_flow, dynamic_mask = prepare_dense_flow(flow, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                            if self.dynamic_model == 'mlp':
                                loss_network += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor2to1_motion*dynamic_mask)
                            else:
                                loss_mapping += flow_weights*l1_loss(supervised_flow*dynamic_mask, coor2to1_motion*dynamic_mask)


                        loss_mapping += get_loss_mapping(
                            self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), dynamic=dynamic,
                        )

                else:
                    loss_mapping += get_loss_mapping(
                        self.config, image, depth, viewpoint, opacity, rm_dynamic=not (dynamic_network or dynamic_render), mask=mask,
                    )

                if dynamic_network and self.gaussians.deform_init and self.dynamic_model == 'mlp':
                    loss_network += 1e-4 * self.gaussians.deform.deform.elastic_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)
                    loss_network += 1e-4 * self.gaussians.deform.deform.arap_loss(t=viewpoint.fid, delta_t=5*self.gaussians.time_interval)
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)

            view_budget_scale=1.
            if view_limit or int(options.get('history_views',2))!=2:
                reference_views=len(current_window)+min(2,len(random_viewpoint_stack))
                view_budget_scale=reference_views/max(1,len(selected_views)+len(random_views))
                loss_mapping*=view_budget_scale
            if (self.dynamic_model=='offset' and not static_stage
                    and self.gaussians.fourier is not None):
                node_ids=[self.viewpoints[key].uid for key in current_window if key in self.viewpoints]
                temporal_loss=self.gaussians.fourier.regularization(
                    self.gaussians.get_opacity,self.gaussians.dygs,node_ids,self.gaussians.kf_list)
                if temporal_loss is not None:
                    loss_mapping+=temporal_loss
            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += getattr(self,'isotropic_weight',10.) * isotropic_loss.mean()

            self.last_loss = float(loss_mapping.detach())
            retain_graph=not options.get('memory_efficient',False) or self.dynamic_model=='mlp'
            loss_mapping.backward(retain_graph=retain_graph)

            gaussian_split = False
            ## Deinsifying / Pruning Gaussians
            with torch.no_grad():
                self.occ_aware_visibility = {}
                for idx,selected_index in enumerate(selected_views):
                    kf_idx = current_window[selected_index]
                    n_touched = n_touched_acm[idx]
                    self.occ_aware_visibility[kf_idx] = (n_touched > 0).long()

                # # compute the visibility of the gaussians
                # # Only prune on the last iteration and when we have full window
                if prune:
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 3
                        self.gaussians.n_obs.fill_(0)
                        for window_idx, visibility in self.occ_aware_visibility.items():
                            self.gaussians.n_obs += visibility.cpu()
                        to_prune = None
                        if prune_mode == "odometry":
                            to_prune = self.gaussians.n_obs < 3
                            # make sure we don't split the gaussians, break here.
                        if prune_mode == "slam":
                            # only prune keyframes which are relatively new
                            sorted_window = sorted(current_window, reverse=True)
                            mask = self.gaussians.unique_kfIDs >= sorted_window[2]
                            if not self.initialized:
                                mask = self.gaussians.unique_kfIDs >= 0
                            to_prune = torch.logical_and(
                                self.gaussians.n_obs <= prune_coviz, mask
                            )
                        if to_prune is not None and self.monocular:
                            self.gaussians.prune_points(to_prune.cuda())
                            for idx in range((len(current_window))):
                                current_idx = current_window[idx]
                                self.occ_aware_visibility[current_idx] = (
                                    self.occ_aware_visibility[current_idx][~to_prune]
                                )
                        if not self.initialized:
                            self.initialized = True
                            Log("Initialized 4DGS-SLAM", tag="Backend")



                    return False

                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx], visibility_filter_acm[idx],
                        gradient_scale=1/view_budget_scale,
                    )

                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset and (i>(iters//2) or (self.dynamic_model=='offset'))
                )

                if rm_initdy:
                    update_gaussian = (iters - i-10 == 0)  #


                # TODO
                if update_gaussian:
                    if hasattr(self,'gate_densification'):
                        self.gate_densification()
                    print(f'update gaussians in iteration {self.iteration_count}')
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    gaussian_split = True

                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ) and ((i>(iters//2)) or (self.dynamic_model=='offset')):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)
                    gaussian_split = True



                self.keyframe_optimizers.step()
                self.keyframe_scheduler.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                for cam_idx in range(min(frames_to_optimize, len(current_window))):
                    viewpoint = self.viewpoint_stack[cam_idx]
                    if viewpoint.uid == 0:
                        continue
                    update_pose(viewpoint)

                if self.dynamic_model == 'mlp':
                    if (dynamic_network) and self.gaussians.deform_init:
                        loss_network.backward()
                        self.gaussians.deform.optimizer.step()
                        self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
                        self.keyframe_optimizers.zero_grad(set_to_none=True)

                    if i>(iters//2):
                        self.gaussians.optimizer.step()
                        self.gaussians.optimizer.zero_grad(set_to_none=True)
                        self.gaussians.update_learning_rate(self.iteration_count)
                    else:
                        self.gaussians.optimizer.zero_grad(set_to_none=True)

                else:

                    self.gaussians.optimizer.step()
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
                    self.gaussians.update_learning_rate(self.iteration_count)



            self.completed_mapping_iterations=i+1
            dense_dynamic_completed|=not static_stage and not sparse_flow
            if hasattr(self,'record_optimization'):
                self.record_optimization(i+1,[current_window[v] for v in selected_views],random_uids)
            if budget_exhausted(time.perf_counter()-mapping_started,i+1,iters,
                                float(options.get('mapping_seconds',0)),int(options.get('minimum_mapping_iterations',20)),
                                require_dense=bool(options.get('sparse_flow',False)),dense_completed=dense_dynamic_completed):
                break

        return gaussian_split

    def color_refinement(self, dynamic_network=False):
        Log("Starting color refinement")


        opacity_only = getattr(self, 'options', {}).get('refine_opacity_only', False)
        flow_weights = 0. if opacity_only else self.config["Training"]["flow_loss"]

        iteration_total = self.refine_iterations
        for iteration in tqdm(range(1, iteration_total + 1)):
            if getattr(self,'refine_exposure',False):
                self.keyframe_optimizers.zero_grad(set_to_none=True)
            loss = 0
            viewpoint_idx_stack = list(getattr(self, 'refinement_view_ids', self.viewpoints.keys()))
            viewpoint_list = []
            view_limit=int(getattr(self,'options',{}).get('refine_view_limit',0))
            if view_limit:
                viewpoint_idx_stack=rotating_views(viewpoint_idx_stack[::-1],iteration-1,view_limit)
            for _ in range(min(10, len(viewpoint_idx_stack))):
                scaling = 0
                viewpoint_cam_idx = viewpoint_idx_stack.pop(
                    random.randint(0, len(viewpoint_idx_stack) - 1)
                )
                viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
                viewpoint_list.append(viewpoint_cam_idx)

                if self.dynamic_model == 'mlp':
                    if dynamic_network and self.gaussians.deform_init:
                        time_input = self.gaussians.deform.deform.expand_time(viewpoint_cam.fid)
                        N = time_input.shape[0]
                        d_values = self.gaussians.deform.step(self.gaussians.get_dygs_xyz.detach(), time_input, #+ast_noise,
                                                        iteration=0, feature=None,
                                                        motion_mask=self.gaussians.motion_mask,
                                                        camera_center=viewpoint_cam.camera_center,
                                                        time_interval=self.gaussians.time_interval)
                        dxyz = d_values['d_xyz']
                        d_rot, d_scale = d_values['d_rotation'], d_values['d_scaling']
                        d_opac, d_color=d_values['d_opacity'], d_values["d_color"]
                    else:
                        dxyz, d_rot, d_scale, d_opac, d_color = 0, 0, 0, None, None
                elif self.dynamic_model == 'offset':
                    dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint_cam.uid))
                    d_rot = 0
                    d_scale, d_opac, d_color = 0, None, None

                render_pkg = render(
                        viewpoint_cam, self.gaussians, self.pipeline_params, self.background, dynamic=False, dx=dxyz, ds=d_scale, dr=d_rot, do=d_opac, dc=d_color,
                        differentiable_opacity=self.config['Training'].get('geometry_depth')=='expected',
                )

                image, depth, visibility_filter, radii = (
                    render_pkg["render"],
                    render_pkg["depth"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                )


                if self.dynamic_model == 'mlp' or getattr(self,'refine_exposure',False):
                    image = (torch.exp(viewpoint_cam.exposure_a)) * image + viewpoint_cam.exposure_b

                from ..photometric import camera_image
                gt_image = camera_image(viewpoint_cam,image.device)
                depth = geometry_depth(self.config,depth,render_pkg['opacity'])
                gt_depth = torch.from_numpy(viewpoint_cam.depth).to(
                    dtype=torch.float32, device=image.device
                )[None]
                depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
                if dynamic_network:
                    Ll1 = l1_loss(image, gt_image)
                    loss += (1.0 - self.opt_params.lambda_dssim) * (
                        Ll1
                    ) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image))
                    if self.dynamic_model == 'mlp':
                        loss += 1e-4 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=5*self.gaussians.time_interval, t_samp_num=8)  #1e-1 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=20*self.gaussians.time_interval)

                else:
                    Ll1 = l1_loss(image, gt_image, mask=motion_static(viewpoint_cam))
                    loss += (1.0 - self.opt_params.lambda_dssim) * (
                        Ll1
                    ) + self.opt_params.lambda_dssim * (1.0 - ssim(image, gt_image, mask=motion_static(viewpoint_cam)))
                    depth_pixel_mask = motion_static(viewpoint_cam).view(*gt_depth.shape) * depth_pixel_mask

                l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)
                loss += 0.1*l1_depth.mean()
                if not opacity_only and (getattr(self,'sparse_geometry',None) is not None or getattr(self,'deformation_prior',None) is not None):
                    loss+=self.geometry_loss(viewpoint_cam,dxyz)

                if not opacity_only and 'mask_loss' in self.config['Training'] and self.config["Training"]["mask_loss"] > 0:
                    use_mask_loss = True
                    render_pkg_dygs = render(
                        viewpoint_cam,
                        self.gaussians,
                        self.pipeline_params,
                        torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"),
                        dynamic=False,
                        dx=dxyz,
                        ds=d_scale,
                        dr=d_rot,
                        do=d_opac,
                        dc=d_color,
                        mask=(self.gaussians.dygs==True),
                        render_mask=True,
                    )

                    mask_loss = motion_bce(render_pkg_dygs["render"][0:1, :, :], viewpoint_cam,
                                           weight=motion_static(viewpoint_cam).unsqueeze(0).type(torch.float32)+1e-6)


                    loss += 0.1 * self.config["Training"]["mask_loss"] * mask_loss


                sparse_flow=self.sparse_flow_active(iteration) if hasattr(self,'sparse_flow_active') else False
                if sparse_flow and self.dynamic_model=='offset' and flow_weights>0:
                    loss+=.5*flow_weights*self.sparse_flow_loss(viewpoint_cam)
                if not sparse_flow and self.dynamic_model == 'offset' and flow_weights > 0:
                    closest_keyframe = self.find_closest_keyframe(viewpoint_cam.uid)
                    if closest_keyframe is not None:
                        flow, flow_back = viewpoint_cam.generate_flow(viewpoint_cam.original_image, self.viewpoints[closest_keyframe].original_image, ds=self.flow_ds)

                        d_xyz2 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(self.viewpoints[closest_keyframe].uid))
                        d_rot2 = 0
                        d_value2 = {"d_rotation": d_rot2, "d_scaling": 0, "d_opacity": None, "d_color": None}

                        ## backward flow
                        render_pkg2 = render_flow(pc=self.gaussians, viewpoint_camera1=viewpoint_cam, viewpoint_camera2=self.viewpoints[closest_keyframe], d_xyz1=dxyz, d_xyz2=d_xyz2, d_rotation1=d_rot, d_scaling1=d_scale, scale_const=None,
                                                  ds=self.flow_ds)
                        coor1to2_motion = render_pkg2["render"][:2].permute(1, 2, 0)


                        # using motion_mask
                        dynamic_mask = motion_dynamic(viewpoint_cam).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()
                        supervised_flow, dynamic_mask = prepare_dense_flow(flow_back, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                        loss += 0.5 * flow_weights*l1_loss(supervised_flow*dynamic_mask, coor1to2_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(supervised_flow, coor1to2_motion, mask=dynamic_mask)
                            flow_grad_weight = self.config["Training"]["flow_grad_loss"]
                            loss += 0.1 * flow_grad_weight*flow_grad_loss


                        ## forward flow
                        render_pkg_back = render_flow(pc=self.gaussians, viewpoint_camera1=self.viewpoints[closest_keyframe], viewpoint_camera2=viewpoint_cam, d_xyz1=d_xyz2, d_xyz2=dxyz, d_rotation1=d_value2["d_rotation"], d_scaling1=d_value2["d_scaling"], scale_const=None,
                                                      ds=self.flow_ds)
                        coor2to1_motion = render_pkg_back["render"][:2].permute(1, 2, 0)
                        # using motion_mask
                        dynamic_mask = motion_dynamic(self.viewpoints[closest_keyframe]).unsqueeze(0).permute(1, 2, 0).repeat(1,1,2).detach()


                        supervised_flow, dynamic_mask = prepare_dense_flow(flow, dynamic_mask, enabled=getattr(self, 'flow_validity_masking', getattr(self, 'temporal_motion_support', False)))
                        loss += 0.5 * flow_weights*l1_loss(supervised_flow*dynamic_mask, coor2to1_motion*dynamic_mask)

                        if "flow_grad_loss" in self.config["Training"]:
                            flow_grad_loss = gradient_loss_flow(supervised_flow, coor2to1_motion, mask=dynamic_mask)
                            loss += 0.1 * flow_grad_weight*flow_grad_loss



            if opacity_only and getattr(self, '_ray_pairs', None):
                from ..opacity_ray_runtime import sample_auxiliary, accumulate_pair_mean
                indices = self._ray_sampler.draw(self.options.get('refine_opacity_ray_samples', 1))
                pairs = [self._ray_pairs[index] for index in indices]
                names = ('_gmm_logits','_gmm_opacity_means','_gmm_opacity_scales','_gmm_amp')
                parameters = [getattr(self.gaussians,name) for name in names]
                positive = float(loss.detach())
                weight = self.options['refine_opacity_ray_weight']
                view_scale = min(10,len(self.viewpoints))/len(viewpoint_list) if view_limit else 1.
                raw, grad_norms = accumulate_pair_mean(pairs, weight * view_scale, parameters,
                                                       lambda pair: sample_auxiliary(self, pair))
                auxiliary = torch.stack(raw).mean()
                weighted = weight * auxiliary
                loss += weighted
                values = torch.stack(raw).cpu().tolist()
                gradients = torch.stack(grad_norms).cpu().tolist()
                samples = [{'pair_index':index,'epoch':epoch,'uid':pair['uid'],'row':pair['row'],
                            'pixels':len(pair['pixels']),'raw_auxiliary':value,
                            'weighted_gradient_group_norms':dict(zip(names,norm))}
                           for index,epoch,pair,value,norm in zip(indices,self._ray_sampler.last_epochs,pairs,values,gradients)]
                with (self.output/'opacity_ray_journal.jsonl').open('a') as journal:
                    journal.write(json.dumps({'iteration':iteration,'samples':samples,
                                  'marginal_probability_per_pair':1./len(self._ray_pairs), 'view_budget_scale':view_scale,
                                  'sampling':'independent shuffled complete cycles',
                                  'objective':'mean over confirmed pairs', 'positive_before_ray':positive,
                                  'raw_auxiliary_mean':float(auxiliary), 'weighted_auxiliary':float(weighted)})+'\n')
            if view_limit:
                loss*=min(10,len(self.viewpoints))/len(viewpoint_list)
            if self.dynamic_model=='offset' and self.gaussians.fourier is not None:
                temporal_loss=self.gaussians.fourier.regularization(
                    self.gaussians.get_opacity,self.gaussians.dygs,viewpoint_list,self.gaussians.kf_list)
                if temporal_loss is not None:
                    loss+=temporal_loss
            scaling = self.gaussians.get_scaling
            # print('scaling.shape:', scaling.shape)
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            if not opacity_only:
                loss += getattr(self,'isotropic_weight',10.) * isotropic_loss.mean()

            # print('viewpoint_list:', viewpoint_list)





            #if dynamic_network:
            #    loss += 1e-2 * self.gaussians.deform.deform.arap_loss(t=viewpoint_cam.fid, delta_t=20*self.gaussians.time_interval)
            loss.backward()

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(iteration)
                if getattr(self,'refine_exposure',False):
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                if dynamic_network and self.gaussians.deform_init:
                    self.gaussians.deform.optimizer.step()
                    self.gaussians.deform.optimizer.zero_grad(set_to_none=True)
            if hasattr(self,'record_refinement'):
                self.record_refinement(iteration,loss,viewpoint_list)
        Log("Map refinement done")

    def fill_depth_holes_with_motion_nn_np(self, depth: np.ndarray,
                                       new_mask: np.ndarray,
                                       motion_mask: np.ndarray) -> np.ndarray:
        depth = depth.copy()
        new_mask = new_mask.astype(bool)
        motion_mask = motion_mask.astype(bool)

        invalid = (depth == 0) & new_mask
        seeds = motion_mask & (depth != 0)

        if not invalid.any() or not seeds.any():
            return depth

        # Option 1: get only indices
        idx = ndi.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        rr = idx[0][invalid]   # rows of nearest seed
        cc = idx[1][invalid]   # cols of nearest seed

        # Option 2 (equivalent): _, idx = ndi.distance_transform_edt(~seeds, return_indices=True)

        depth[invalid] = depth[rr, cc]
        return depth

    def rgbd2pcd(self, depth, w2c, k, project_to_cam_w_scale=None):
        """
        depth: [H,W] z-depth in camera coords (meters)
        w2c:   [4,4] world->camera
        k:     [3,3] intrinsics
        self.def_pix: [N,3] homogeneous pixel coords (u, v, 1) at pixel centers
        """
        device = depth.device
        dtype  = torch.float32

        invk = torch.linalg.inv(torch.as_tensor(k,   device=device, dtype=dtype))
        c2w  = torch.linalg.inv(torch.as_tensor(w2c, device=device, dtype=dtype))

        # Unnormalized camera rays; rays[...,2] == 1
        def_pix = self.def_pix.to(device=device, dtype=dtype)          # [N,3] = (u, v, 1)
        rays    = (invk @ def_pix.T).T                                 # [N,3]

        z = depth.reshape(-1).to(dtype)                                # [N]
        pts_cam = rays * z[:, None]                                    # [N,3]; Z_cam == z

        if project_to_cam_w_scale is not None:
            s = project_to_cam_w_scale / pts_cam[:, 2].clamp_min(1e-12)
            pts_cam = pts_cam * s[:, None]

        ones  = torch.ones((pts_cam.shape[0], 1), device=device, dtype=dtype)
        pts4  = torch.cat([pts_cam, ones], dim=-1)                     # [N,4]
        pts_w = (c2w @ pts4.T).T[:, :3]                                # [N,3]
        return pts_w, z > 0.01

    def get_uv_coordinates(self, uvz, H, W):
        u = uvz[:, 0]  # x in [-1, 1]
        v = uvz[:, 1]  # y in [-1, 1]

        # Validity mask for finite coords within [-1, 1]
        finite   = torch.isfinite(u) & torch.isfinite(v)
        # in_range = (u >= -1) & (u <= 1) & (v >= -1) & (v <= 1)
        # mask_valid = finite & in_range
        mask_valid = finite

        idx_valid = torch.nonzero(mask_valid, as_tuple=False).squeeze(1)
        if idx_valid.numel() == 0:
            return

        u_valid = u[idx_valid]
        v_valid = v[idx_valid]

        # Map NDC [-1,1] -> pixel indices [0..W-1]/[0..H-1], nearest neighbor
        # x = ((u+1)/2)*(W-1), y = ((v+1)/2)*(H-1)
        x = (((u_valid + 1) * 0.5) * (W - 1)).round().long()
        y = (((v_valid + 1) * 0.5) * (H - 1)).round().long()

        # (Paranoia clamp to be safe against tiny numeric drift)
        x = x.clamp(0, W - 1)
        y = y.clamp(0, H - 1)

        lin_idx   = y * W + x                    # [K]

        return lin_idx, idx_valid

    def insertion_mask(self, viewpoint, flow, closest_viewpoint):
        image = viewpoint.original_image.to(self.device)
        closest_image = closest_viewpoint.original_image.to(self.device)
        motion_mask = viewpoint.motion_mask


        alpha = 0.5
        if image.dtype != torch.float32:
            image = image.float()
        if image.max() > 1.0:
            image = image / 255.0
        if image.ndim == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0).contiguous()  # CHW -> HWC

        if closest_image.ndim == 3 and closest_image.shape[0] == 3:
            closest_image = closest_image.permute(1, 2, 0).contiguous()  # CHW -> HWC

        H, W, _ = image.shape
        device = image.device
        dtype = image.dtype
        assert motion_mask.shape == (H, W) and flow.shape == (H, W, 2)

        # --- source pixels to warp ---
        src_mask = motion_dynamic(viewpoint)

        if self.depth_check:
            dxyz = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(viewpoint.uid))
            d_rot = 0
            d_scale, d_opac, d_color = 0, None, None


            render_pkg = render(
                viewpoint,
                self.gaussians,
                self.pipeline_params,
                self.background,
                dynamic=False,
                dx=dxyz,
                ds=d_scale,
                dr=d_rot,
                do=d_opac,
                dc=d_color,
            )

            if getattr(self,'options',{}).get('selective_birth',False):
                self._insertion_package={k:render_pkg[k].detach() for k in ('render','depth','opacity')}
            rendered_depth = geometry_depth(self.config,render_pkg['depth'],render_pkg['opacity']).squeeze()
            depth_map = torch.from_numpy(viewpoint.depth).to(device=device, dtype=dtype)
            # print('render_depth.shape:', rendered_depth.shape, 'depth_map.shape:', depth_map.shape)
            depth_diff = rendered_depth - depth_map
            depth_threshold = 0.05  # meters
            depth_mask = (depth_diff.abs() > depth_threshold)
            src_mask = src_mask & depth_mask

        # --- absolute destination coords ---
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij"
        )

        flow_px = torch.zeros_like(flow, dtype=dtype, device=device)
        flow_px[..., 0] = flow[..., 0] * (W - 1) / 2.0  # NDC to pixels
        flow_px[..., 1] = flow[..., 1] * (H - 1) / 2.0
        xw = xx + flow_px[..., 0]
        yw = yy + flow_px[..., 1]

        # --- out-of-bounds ---
        in_bounds = (xw >= 0) & (xw <= (W - 1)) & (yw >= 0) & (yw <= (H - 1))


        if self.insertion_type == 'new':
            # Additional check that the warped pixel lands on a motion region

            x_norm = (xw / (W - 1)) * 2 - 1
            y_norm = (yw / (H - 1)) * 2 - 1

            # Stack into a grid of shape [1, H, W, 2]
            grid = torch.stack((x_norm, y_norm), dim=-1).unsqueeze(0)

            # Prepare motion_mask for sampling: [1, 1, H, W]
            enlarged_closest_motion_mask, _ = self.enlarge_false(~motion_dynamic(closest_viewpoint), pixels=5, outside_is_false=True)

            mask = enlarged_closest_motion_mask.unsqueeze(0).unsqueeze(0).to(dtype=dtype)

            # Bilinear sampling
            sampled_mask = F.grid_sample(mask, grid, align_corners=True)

            # Back to [H, W]
            sampled_mask = sampled_mask.squeeze().to(torch.bool)

            out_mask = src_mask & ((~in_bounds) | sampled_mask)
            if getattr(viewpoint, 'temporal_motion', False) or getattr(viewpoint, 'uncertainty_only', False):
                known = F.grid_sample(motion_known(closest_viewpoint)[None, None].float(), grid,
                                      align_corners=True).squeeze() > .999
                out_mask &= (~in_bounds) | known
        else:
            out_mask = src_mask & (~in_bounds)
        if getattr(viewpoint, 'temporal_motion', False):
            out_mask &= in_bounds & torch.isfinite(flow).all(-1) & (viewpoint.nonrigid_evidence != 0)

        # --- discrete warped mask ---
        xi = torch.round(xw).to(torch.int64)
        yi = torch.round(yw).to(torch.int64)
        valid = src_mask & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        warped_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
        warped_mask[yi[valid], xi[valid]] = True

        # --- helper to overlay mask on image ---
        def overlay_mask(img, mask, color):
            blended = img.clone()
            overlay = torch.zeros_like(img)
            overlay[..., 0] = color[0]
            overlay[..., 1] = color[1]
            overlay[..., 2] = color[2]
            mask3 = mask.unsqueeze(-1).expand_as(img)
            blended[mask3] = (1 - alpha) * img[mask3] + alpha * overlay[mask3]
            return blended

        # --- apply three colors ---
        img_src    = overlay_mask(image, src_mask,    (1.0, 1.0, 0.0))  # yellow
        img_warped = overlay_mask(closest_image, warped_mask, (0.0, 1.0, 1.0))  # cyan
        img_out    = overlay_mask(image, out_mask,    (1.0, 0.0, 1.0))  # magenta

        # --- visualize side by side ---
        if self.save_results:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, img, title in zip(
                axes,
                [img_src, img_warped, img_out],
                ["motion_mask == 0 (source)", "warped (in-bounds)", "warped out-of-image"]
            ):
                ax.imshow(img.cpu().numpy())
                ax.set_title(title)
                ax.axis("off")

            output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
            os.makedirs(output_dir, exist_ok=True)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion.png'), dpi=150)
            plt.close()

            plt.imshow(closest_viewpoint.motion_mask.cpu().numpy(), cmap='gray')
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion_prev.png'), dpi=150)
            plt.close()

            plt.imshow(out_mask.cpu().numpy(), cmap='gray')
            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f'mapping_{viewpoint.uid}_insertion_out.png'), dpi=150)
            plt.close()

        return out_mask

    def smooth_deformation_knn_radius(
        self,
        points,        # [N, 3]
        deform,        # [N, 3]
        k = 16,                 # max neighbors to consider
        r_max = None,  # maximum neighbor distance (same units as points). None = no cutoff
        weighting = "inv_dist", # "inv_dist" | "gaussian" | "uniform"
        sigma = 0.05,         # for gaussian weighting
        include_self = True,   # keep the point itself (distance 0) as a neighbor
        eps = 1e-8,
    ):
        """
        Smooth a per-point deformation field using KNN with an optional radius cutoff.

        The weight for neighbor j of point i depends on ||x_i - x_j|| (and optionally on r_max).
        If r_max is given, neighbors farther than r_max are ignored (weight = 0).
        If only the self-neighbor remains, the deformation is unchanged for that point.

        Returns:
            deform_smooth: [N, 3]
        """
        assert points.ndim == 2 and points.shape[1] == 3
        assert deform.shape == points.shape

        device = points.device
        dtype = points.dtype
        N = points.shape[0]

        P = points[None, ...]  # [1, N, 3]
        Q = points[None, ...]  # [1, N, 3]

        K_eff = k if include_self else (k + 1)

        knn = knn_points(P, Q, K=K_eff, return_nn=False)
        dists2 = knn.dists.squeeze(0)
        idx    = knn.idx.squeeze(0)

        if not include_self:
            dists2 = dists2[:, 1:]
            idx    = idx[:, 1:]

        deform_neighbors = deform[idx, :]

        if weighting == "uniform":
            w = torch.ones_like(dists2, dtype=dtype, device=device)
        elif weighting == "inv_dist":
            w = 1.0 / (torch.sqrt(dists2 + eps) + eps)
        elif weighting == "gaussian":
            w = torch.exp(-dists2 / (2.0 * (sigma ** 2) + eps))
        else:
            raise ValueError(f"Unknown weighting: {weighting}")

        if r_max is not None:
            r2 = (r_max ** 2)
            mask_in = (dists2 <= r2)
            w = w * mask_in.to(dtype)

        if include_self:
            w[:, 0] = torch.clamp(w[:, 0], min=eps)

        w_sum = w.sum(dim=-1, keepdim=True) + eps
        w_norm = w / w_sum


        deform_smooth = (w_norm[..., None] * deform_neighbors).sum(dim=1)
        return deform_smooth

    def enlarge_false(self, mask: torch.Tensor, pixels: int = 2, outside_is_false: bool = True):
        """
        Enlarge the False regions of a boolean mask by `pixels` and
        also return a mask marking the newly enlarged pixels.

        Args:
            mask: Bool tensor [H, W]
            pixels: Number of pixels to enlarge the False regions
            outside_is_false: If True, treat out-of-bounds as False

        Returns:
            enlarged_mask: Bool tensor [H, W] after enlarging False regions
            enlarged_region: Bool tensor [H, W], True where newly turned False
        """
        assert mask.dtype == torch.bool and mask.ndim == 2

        k = 2 * pixels + 1
        inv = (~mask).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        if outside_is_false:
            inv = F.pad(inv, (pixels, pixels, pixels, pixels), value=1.0)
            dilated = F.max_pool2d(inv, kernel_size=k, stride=1, padding=0)
        else:
            dilated = F.max_pool2d(inv, kernel_size=k, stride=1, padding=pixels)

        enlarged_mask = ~(dilated.squeeze(0).squeeze(0) > 0.0)

        # Newly enlarged region = previously True but now turned False
        enlarged_region = mask & (~enlarged_mask)

        return enlarged_mask, enlarged_region

    def apply_flow_offset(self, flow, viewpoint, closest_viewpoint, depth_consistent=True):
        """
        Apply flow offset to the gaussians based on the flow between the current viewpoint and the closest keyframe.
        """
        carnonical_xyz = self.gaussians.get_xyz.clone()[self.gaussians.dygs]
        if carnonical_xyz.shape[0] == 0:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid)
            return
        xyz_at_t1 = carnonical_xyz.detach()  # Detach coordinates of Gaussians here

        d_xyz1 = self.gaussians.get_delta_xyz(self.gaussians.kf_list.index(closest_viewpoint.uid))
        xyz_at_t1 = xyz_at_t1 + d_xyz1

        gaussians_homogeneous_coor_t1 = torch.cat([xyz_at_t1, torch.ones_like(xyz_at_t1[..., :1])], dim=-1)
        full_proj_transform = closest_viewpoint.full_proj_transform
        gaussians_uvz_coor_at_cam1 = gaussians_homogeneous_coor_t1 @ full_proj_transform
        z = gaussians_uvz_coor_at_cam1[..., -1]
        gaussians_uvz_coor_at_cam1 = gaussians_uvz_coor_at_cam1[..., :3] / (gaussians_uvz_coor_at_cam1[..., -1:] + 1e-7)

        H, W, _ = flow.shape
        device = flow.device

        uvz = gaussians_uvz_coor_at_cam1.to(device)



        # Gather
        flow_flat = flow.reshape(-1, 2)          # [H*W, 2]
        coordinates = self.get_uv_coordinates(uvz, H, W)
        if coordinates is None:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid)
            return
        lin_idx, idx_valid = coordinates  # [K]


        enlarged_closest_motion_mask, fillin_closest_mask = self.enlarge_false(~motion_dynamic(closest_viewpoint), pixels=5, outside_is_false=True)
        _, fillin_mask = self.enlarge_false(torch.from_numpy(viewpoint.depth).to(device)==0, pixels=5, outside_is_false=True)


        if depth_consistent:
            closest_depth_map = closest_viewpoint.depth.copy()
            closest_depth_map_filled = self.fill_depth_holes_with_motion_nn_np(closest_depth_map, \
                            ((motion_dynamic(closest_viewpoint).cpu().numpy())*(closest_depth_map==0)) | \
                                fillin_closest_mask.cpu().numpy(), \
                                motion_dynamic(closest_viewpoint).cpu().numpy()
                                # closest_viewpoint.depth>0
                                )
            uvz_depth = torch.gather(torch.from_numpy(closest_depth_map_filled.reshape(-1)).to(device), 0, lin_idx)  # [K]
            diff = torch.abs(uvz_depth - z[idx_valid])
            depth_mask = (diff < 0.3).reshape(-1)  # [K]
            idx_valid = idx_valid[depth_mask]
            lin_idx = lin_idx[depth_mask]

        if idx_valid.numel() == 0:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid)
            return

        lin_idx = lin_idx.view(-1)
        idx_2d = lin_idx.unsqueeze(1).expand(-1, 2)  # [K,2]


        flow_at_uv = torch.gather(flow_flat, 0, idx_2d) # [K,2]
        if getattr(viewpoint, 'temporal_motion', False):
            flow_valid = torch.isfinite(flow_at_uv).all(1)
            flow_at_uv = torch.nan_to_num(flow_at_uv, nan=0., posinf=0., neginf=0.)
        gaussians_uvz_coor_at_cam2 = gaussians_uvz_coor_at_cam1.clone()
        gaussians_uvz_coor_at_cam2[idx_valid] += torch.cat([flow_at_uv, torch.zeros_like(flow_at_uv[:, :1], device=flow_at_uv.device)], dim=-1)



        lin_idx2, idx2_valid = self.get_uv_coordinates(gaussians_uvz_coor_at_cam2, H, W)  # [K]
        lin_idx2 = lin_idx2[idx_valid].view(-1)
        idx2_valid = idx2_valid[idx_valid]


        depth_map = viewpoint.depth.copy()
        depth_map_filled = self.fill_depth_holes_with_motion_nn_np(depth_map,
                    ((motion_dynamic(viewpoint).cpu().numpy())*(depth_map==0)) | \
                        fillin_mask.cpu().numpy(), \
                    motion_dynamic(viewpoint).cpu().numpy()
                        # viewpoint.depth>0
                    )




        deformed_gaussians_xyz, valid_mask = self.rgbd2pcd(depth=torch.from_numpy(depth_map_filled).to(device),
                                               w2c=viewpoint.w2c,
                                               k=viewpoint.intrinsic,)

        valid_mask = valid_mask.to(device)

        sampled = torch.gather(valid_mask, 0, lin_idx2)
        if getattr(viewpoint, 'temporal_motion', False):
            source_uv = uvz[idx_valid, :2]
            target_uv = gaussians_uvz_coor_at_cam2[idx_valid, :2]
            sampled &= (flow_valid & (source_uv.abs() <= 1).all(1) & (target_uv.abs() <= 1).all(1)
                        & motion_known(closest_viewpoint).reshape(-1)[lin_idx]
                        & motion_known(viewpoint).reshape(-1)[lin_idx2])
        sampled_valid_idx = torch.nonzero(sampled, as_tuple=False).squeeze(1)
        idx2_valid = idx2_valid[sampled_valid_idx]
        deformed_gaussians_xyz = deformed_gaussians_xyz[lin_idx2][sampled_valid_idx]

        deformation = deformed_gaussians_xyz - xyz_at_t1[idx2_valid]

        max_motion_mask = torch.norm(deformation, dim=-1) < 1.0
        if max_motion_mask.shape[0] > 0:
            idx2_valid = idx2_valid[max_motion_mask]
            deformation = deformation[max_motion_mask]


            if self.use_knn:
                deformation = self.smooth_deformation_knn_radius(
                    points=xyz_at_t1[idx2_valid],
                    deform=deformation,
                    k=self.knn_n,
                    r_max=self.knn_r,
                    weighting="gaussian",
                    sigma=0.05,
                    include_self=True,
                    eps=1e-8,
                )

            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid, deformation, idx2_valid,
                                            max_motion=0.3)

        else:
            self.gaussians.update_delta_xyz(viewpoint.uid, closest_viewpoint.uid, None, idx2_valid,
                                            max_motion=0.3)


        # --------------------- Visualization ---------------------

        if self.save_results:

            output_dir = os.path.join(self.config["Results"]["save_dir"], "mapping")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            depth_np = depth_map
            depth_viz = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)

            depth_filled_np = depth_map_filled
            depth_filled_viz = (depth_filled_np - depth_filled_np.min()) / (depth_filled_np.max() - depth_filled_np.min() + 1e-8)
            # Setup figure
            fig, axes = plt.subplots(1, 2, figsize=(20, 6))

            axes[0].imshow(depth_viz, cmap='plasma')
            axes[0].set_title("Raw Depth")
            axes[0].axis("off")

            axes[1].imshow(depth_filled_viz, cmap='plasma')
            axes[1].set_title("Filled Depth")
            axes[1].axis("off")

            plt.tight_layout()

            viewpoint_id = viewpoint.uid
            save_path = os.path.join(output_dir, f"mapping_{viewpoint_id}_filldepth.png")
            plt.savefig(save_path)
            plt.close()

            os.makedirs(output_dir, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(20, 6))

            x1 = (((gaussians_uvz_coor_at_cam1[:, 0] + 1) * 0.5) * (W - 1)).round().long()
            y1 = (((gaussians_uvz_coor_at_cam1[:, 1] + 1) * 0.5) * (H - 1)).round().long()

            # (Paranoia clamp to be safe against tiny numeric drift)
            x1 = x1.clamp(0, W - 1)
            y1 = y1.clamp(0, H - 1)



            x2 = (((gaussians_uvz_coor_at_cam2[:, 0] + 1) * 0.5) * (W - 1)).round().long()
            y2 = (((gaussians_uvz_coor_at_cam2[:, 1] + 1) * 0.5) * (H - 1)).round().long()

            # (Paranoia clamp to be safe against tiny numeric drift)
            x2 = x2.clamp(0, W - 1)
            y2 = y2.clamp(0, H - 1)

            mask_viz = torch.zeros(gaussians_uvz_coor_at_cam2.shape[0], dtype=torch.bool, device=device)
            mask_viz[idx2_valid] = True

            axes[0].imshow(closest_viewpoint.original_image.cpu().numpy().transpose(1, 2, 0))
            axes[0].scatter(x1[mask_viz].cpu().numpy(), y1[mask_viz].cpu().numpy(), c='g', s=10, marker='o', alpha=0.2)
            axes[0].scatter(x1[~mask_viz].cpu().numpy(), y1[~mask_viz].cpu().numpy(), c='r', s=10, marker='o', alpha=0.2)
            axes[0].axis("off")

            axes[1].imshow(viewpoint.original_image.cpu().numpy().transpose(1, 2, 0))
            axes[1].scatter(x2[mask_viz].cpu().numpy(), y2[mask_viz].cpu().numpy(), c='g', s=10, marker='o', alpha=0.2)
            axes[1].scatter(x2[~mask_viz].cpu().numpy(), y2[~mask_viz].cpu().numpy(), c='r', s=10, marker='o', alpha=0.2)
            axes[1].axis("off")


            plt.tight_layout()

            plt.axis("off")
            plt.savefig(os.path.join(output_dir, f"mapping_{viewpoint.uid}_debug.png"))
            plt.close()
