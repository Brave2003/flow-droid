"""Locate one incoming RGB-D camera against the existing, frozen static map.

The fixed settings are prospective, un-tuned experiment choices. No map,
exposure, past camera, birth, densification or tracker state is optimized here.
"""
from contextlib import contextmanager
import math
import numbers
import time

import torch
import torch.nn.functional as F

from src.utils.pose_utils import SE3_exp


RELATIVE_TRANSLATION_SIGMA_M = .005
RELATIVE_ROTATION_SIGMA_RAD = .005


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


def validate_relative_prior_weight(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError('relative prior weight must be a finite nonnegative number')
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('relative prior weight must be a finite nonnegative number')
    return weight


def relative_pose_prediction(current_source, previous_source, previous_active):
    """Transport the preceding active correction using only source motion."""
    return (current_source.detach() @ torch.linalg.inv(previous_source.detach())
            @ previous_active.detach()).detach()


def relative_pose_prior(camera, prediction):
    """Relative SE(3) residual at the candidate left camera increment."""
    increment = SE3_exp(torch.cat((camera.cam_trans_delta, camera.cam_rot_delta)))
    candidate = increment @ camera.w2c.detach()
    error = candidate @ torch.linalg.inv(prediction.detach())
    identity = torch.eye(3, dtype=error.dtype, device=error.device)
    translation = (error[:3, 3] / RELATIVE_TRANSLATION_SIGMA_M).square().sum()
    rotation = (error[:3, :3] - identity).square().sum() / (2 * RELATIVE_ROTATION_SIGMA_RAD ** 2)
    return .5 * (translation + rotation)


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
                         rotation_lr=.003, translation_lr=.001, skip_reason=None,
                         relative_prior_weight=0., relative_prediction=None):
    """Optimize the new camera only, before its map node or Gaussians exist."""
    iterations = validate_prebirth_iterations(iterations)
    relative_prior_weight = validate_relative_prior_weight(relative_prior_weight)
    if relative_prior_weight and relative_prediction is None and iterations and skip_reason is None:
        raise ValueError('relative prior requires a previous-node prediction')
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
                  rgbd_initial=None, rgbd_best=None, rgbd_last=None,
                  relative_prior_initial=None, relative_prior_best=None, relative_prior_last=None,
                  relative_prior_prediction=(relative_prediction.detach().cpu().tolist()
                                             if relative_prior_weight and relative_prediction is not None else None),
                  max_translation_gradient=0., max_rotation_gradient=0.,
                  pose_provenance='new_mapping_node_only_source_droid_trajectory_independent',
                  settings=dict(SETTINGS, iterations=iterations, rotation_lr=rotation_lr,
                                translation_lr=translation_lr, relative_prior_weight=relative_prior_weight,
                                relative_translation_sigma_m=RELATIVE_TRANSLATION_SIGMA_M,
                                relative_rotation_sigma_rad=RELATIVE_ROTATION_SIGMA_RAD,
                                relative_prior_terms='weighted'),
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
        rgbd = rgbd_objective(camera, package, support)
        if rgbd is None or not math.isfinite(float(rgbd.detach())):
            result['fallback'] = 'nonfinite_camera_objective'
            return None
        relative = (relative_prior_weight * relative_pose_prior(camera, relative_prediction)
                    if relative_prior_weight else None)
        loss = rgbd + relative if relative is not None else rgbd
        if not math.isfinite(float(loss.detach())):
            result['fallback'] = 'nonfinite_camera_objective'
            return None
        result['rgbd_last'] = float(rgbd.detach())
        result['relative_prior_last'] = float(relative.detach()) if relative is not None else 0.
        return loss, rgbd, relative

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
                initial_values = evaluate(initial)
                if initial_values is None:
                    return result
                initial_loss, _, _ = initial_values
                best_loss = float(initial_loss)
                result['objective_initial'] = best_loss
                result['objective_last'] = best_loss
                result['rgbd_initial'] = result['rgbd_best'] = result['rgbd_last']
                result['relative_prior_initial'] = result['relative_prior_best'] = result['relative_prior_last']
            for _ in range(iterations):
                optimizer.zero_grad(set_to_none=True)
                package = render_fn(camera)
                result['render_calls'] += 1
                values = evaluate(package)
                if values is None:
                    break
                loss, rgbd, relative = values
                objective = float(loss.detach())
                result['objective_last'] = objective
                if objective < best_loss:
                    best, best_loss = camera.w2c.detach().clone(), objective
                    result['rgbd_best'] = result['rgbd_last']
                    result['relative_prior_best'] = result['relative_prior_last']
                if not rgbd.requires_grad:
                    result['fallback'] = 'missing_camera_gradient'
                    break
                gradients = torch.autograd.grad(rgbd, parameters, allow_unused=True)
                if any(g is None for g in gradients):
                    result['fallback'] = 'missing_camera_gradient'
                    break
                if relative is not None:
                    prior_gradients = torch.autograd.grad(relative, parameters, allow_unused=True)
                    if any(g is None for g in prior_gradients):
                        result['fallback'] = 'missing_camera_gradient'
                        break
                    gradients = tuple(g + p for g, p in zip(gradients, prior_gradients))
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
                final_values = evaluate(final)
                if final_values is not None:
                    objective = float(final_values[0])
                    result['objective_last'] = objective
                    if objective < best_loss:
                        best, best_loss = camera.w2c.detach().clone(), objective
                        result['rgbd_best'] = result['rgbd_last']
                        result['relative_prior_best'] = result['relative_prior_last']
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
