"""Locate one incoming RGB-D camera against the existing, frozen static map.

The fixed settings are prospective, un-tuned experiment choices. No map,
exposure, past camera, birth, densification or tracker state is optimized here.
"""
from contextlib import contextmanager
import math
import time

import torch
import torch.nn.functional as F

from src.utils.pose_utils import SE3_exp


SETTINGS = dict(min_support_pixels=256, opacity_threshold=.9,
                min_measured_depth_m=.01, opacity_clamp_min=1e-6,
                depth_tolerance_m=.05, depth_tolerance_relative=.02,
                rgb_scale=.05, depth_scale_m=.05, rgb_weight=.95,
                max_translation_step_m=.005, max_rotation_step_rad=.005,
                max_translation_total_m=.05, max_rotation_total_rad=math.radians(3),
                support_policy='fixed_initial_static_rgbd', depth_representation='expected_static',
                optimizer='Adam', adam_betas=[.9, .999], adam_eps=1e-8,
                tuning='prospective_fixed_untuned')


def validate_prebirth_iterations(value):
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('prebirth_pose_iterations must be a nonnegative integer') from exc
    if isinstance(value, bool) or count != value or count < 0:
        raise ValueError('prebirth_pose_iterations must be a nonnegative integer')
    return count


@contextmanager
def frozen_map(gaussians):
    """Restore flags without touching map values, existing grads or Adam state."""
    parameters = {id(p): p for group in gaussians.optimizer.param_groups for p in group['params']}
    flags = [(p, p.requires_grad) for p in parameters.values()]
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in flags:
            parameter.requires_grad_(requires_grad)


def static_support(camera, package):
    rgb = camera.original_image.to(camera.R.device)
    depth = torch.as_tensor(camera.depth, device=camera.R.device)
    opacity = package['opacity'][0]
    expected = package['depth'][0] / opacity.clamp_min(SETTINGS['opacity_clamp_min'])
    support = (camera.motion_mask & torch.isfinite(rgb).all(0)
               & torch.isfinite(depth) & (depth > SETTINGS['min_measured_depth_m'])
               & torch.isfinite(package['render']).all(0)
               & torch.isfinite(expected) & torch.isfinite(opacity)
               & (opacity >= SETTINGS['opacity_threshold'])
               & ((expected - depth).abs() <= SETTINGS['depth_tolerance_m']
                  + SETTINGS['depth_tolerance_relative'] * depth))
    return support.detach()


def rgbd_objective(camera, package, support):
    """Always evaluate the initial support; moving out of it cannot drop a loss."""
    image = package['render'][:, support]
    depth = (package['depth'][0] / package['opacity'][0].detach().clamp_min(SETTINGS['opacity_clamp_min']))[support]
    rgb = camera.original_image.to(image.device)[:, support]
    measured = torch.as_tensor(camera.depth, device=image.device)[support]
    if not bool(torch.isfinite(image).all() & torch.isfinite(depth).all()):
        return None
    color_loss = F.smooth_l1_loss(image / SETTINGS['rgb_scale'], rgb / SETTINGS['rgb_scale'])
    depth_loss = F.smooth_l1_loss(depth / SETTINGS['depth_scale_m'], measured / SETTINGS['depth_scale_m'])
    return SETTINGS['rgb_weight'] * color_loss + (1 - SETTINGS['rgb_weight']) * depth_loss


@torch.no_grad()
def commit_camera_increment(camera, source):
    """Bound and commit a left SE(3) step, retaining camera Parameter identity."""
    translation, rotation = camera.cam_trans_delta, camera.cam_rot_delta
    accepted = bool(torch.isfinite(translation).all() & torch.isfinite(rotation).all())
    if accepted:
        for value, bound in ((translation, SETTINGS['max_translation_step_m']),
                             (rotation, SETTINGS['max_rotation_step_rad'])):
            value.mul_(min(1., bound / max(float(value.norm()), 1e-12)))
        candidate = SE3_exp(torch.cat((translation, rotation))) @ camera.w2c.detach()
        relative = candidate[:3, :3] @ source[:3, :3].T
        angle = torch.acos(((relative.trace() - 1) / 2).clamp(-1, 1))
        displacement = torch.linalg.inv(candidate)[:3, 3] - torch.linalg.inv(source)[:3, 3]
        accepted = (bool(torch.isfinite(candidate).all())
                    and float(displacement.norm()) <= SETTINGS['max_translation_total_m']
                    and float(angle) <= SETTINGS['max_rotation_total_rad'])
        if accepted:
            camera.update_RT(candidate[:3, :3].clone(), candidate[:3, 3].clone())
    translation.zero_()
    rotation.zero_()
    return accepted


def refine_prebirth_pose(camera, gaussians, render_fn, *, iterations,
                         rotation_lr=.003, translation_lr=.001, skip_reason=None):
    """Optimize the new camera only, before its map node or Gaussians exist."""
    iterations = validate_prebirth_iterations(iterations)
    device = camera.R.device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    source = camera.source_w2c.detach().clone()
    initial_pose = camera.w2c.detach().clone()
    result = dict(status='disabled' if iterations == 0 else 'fallback', fallback=None,
                  support_pixels=0, effective_support_pixels=0, effective_support_history=[],
                  static_observation_pixels=int(camera.motion_mask.sum()),
                  updates=0, rejected_updates=0, render_calls=0,
                  objective_initial=None, objective_best=None, objective_last=None,
                  max_translation_gradient=0., max_rotation_gradient=0.,
                  pose_provenance='new_mapping_node_only_source_droid_trajectory_independent',
                  settings=dict(SETTINGS, iterations=iterations, rotation_lr=rotation_lr,
                                translation_lr=translation_lr),
                  source_w2c_before=source.cpu().tolist(),
                  active_w2c_before=initial_pose.cpu().tolist())
    parameters = (camera.cam_rot_delta, camera.cam_trans_delta)
    flags = [p.requires_grad for p in parameters]
    best, best_loss = initial_pose.clone(), float('inf')

    def evaluate(package):
        effective = int(static_support(camera, package).logical_and(support).sum())
        result['effective_support_pixels'] = effective
        result['effective_support_history'].append(effective)
        if effective < SETTINGS['min_support_pixels']:
            result['fallback'] = 'lost_static_support'
            return None
        loss = rgbd_objective(camera, package, support)
        if loss is None or not math.isfinite(float(loss.detach())):
            result['fallback'] = 'nonfinite_camera_objective'
            return None
        return loss

    try:
        if not iterations:
            return result
        if skip_reason is not None:
            result['fallback'] = skip_reason
            return result
        for parameter in parameters:
            parameter.requires_grad_(True)
        optimizer = torch.optim.Adam([
            {'params': [camera.cam_rot_delta], 'lr': rotation_lr},
            {'params': [camera.cam_trans_delta], 'lr': translation_lr}])
        with frozen_map(gaussians):
            with torch.no_grad():
                initial = render_fn(camera)
                result['render_calls'] += 1
                support = static_support(camera, initial)
                result['support_pixels'] = int(support.sum())
                if result['support_pixels'] < SETTINGS['min_support_pixels']:
                    result['fallback'] = 'insufficient_static_support'
                    return result
                initial_loss = evaluate(initial)
                if initial_loss is None:
                    return result
                best_loss = float(initial_loss)
                result['objective_initial'] = best_loss
                result['objective_last'] = best_loss
            for _ in range(iterations):
                optimizer.zero_grad(set_to_none=True)
                package = render_fn(camera)
                result['render_calls'] += 1
                loss = evaluate(package)
                if loss is None:
                    break
                objective = float(loss.detach())
                result['objective_last'] = objective
                if objective < best_loss:
                    best, best_loss = camera.w2c.detach().clone(), objective
                if not loss.requires_grad:
                    result['fallback'] = 'missing_camera_gradient'
                    break
                gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
                if any(g is None for g in gradients):
                    result['fallback'] = 'missing_camera_gradient'
                    break
                if any(not bool(torch.isfinite(g).all()) for g in gradients):
                    result['fallback'] = 'nonfinite_camera_gradient'
                    break
                for parameter, gradient, name in zip(parameters, gradients, ('rotation', 'translation')):
                    parameter.grad = gradient
                    result[f'max_{name}_gradient'] = max(result[f'max_{name}_gradient'], float(gradient.double().norm()))
                optimizer.step()
                if not commit_camera_increment(camera, source):
                    result['rejected_updates'] += 1
                    result['fallback'] = 'source_relative_pose_bound'
                    break
                result['updates'] += 1
            # Evaluate the last committed step too; delta must be zero here.
            with torch.no_grad():
                final = render_fn(camera)
                result['render_calls'] += 1
                final_loss = evaluate(final)
                if final_loss is not None:
                    objective = float(final_loss)
                    result['objective_last'] = objective
                    if objective < best_loss:
                        best, best_loss = camera.w2c.detach().clone(), objective
        if result['fallback'] is None:
            result['status'] = 'optimized' if best_loss < result['objective_initial'] else 'unchanged'
        return result
    finally:
        with torch.no_grad():
            camera.update_RT(best[:3, :3].clone(), best[:3, 3].clone())
            for parameter, requires_grad in zip(parameters, flags):
                parameter.zero_()
                parameter.grad = None
                parameter.requires_grad_(requires_grad)
        if math.isfinite(best_loss):
            result['objective_best'] = best_loss
        result['source_w2c_after'] = camera.source_w2c.detach().cpu().tolist()
        result['active_w2c_after'] = camera.w2c.detach().cpu().tolist()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        result['seconds'] = time.perf_counter() - started
