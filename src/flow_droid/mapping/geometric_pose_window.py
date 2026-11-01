"""Bounded pose-only static ICP with multiview and source-motion factors.

Map/observation tensors are detached copies. Geometry is solved on CPU in an
at-most 6*window system; no Gaussian, offset, exposure or optimizer is touched.
The same interface accepts offline input frames against a future fixed map.
"""
from dataclasses import dataclass
import math
import numbers
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from src.utils.pose_utils import SE3_exp


SETTINGS = dict(iterations=15, max_observation_points=512, max_map_points=100000,
    min_correspondences=24, max_map_distance_m=.10, max_pair_distance_m=.08,
    depth_tolerance_m=.05, depth_tolerance_relative=.02, geometry_sigma_m=.02,
    huber_delta=1., pair_weight=.5, relative_prior_weight=.02,
    relative_translation_sigma_m=.02, relative_rotation_sigma_rad=.02,
    max_translation_step_m=.005, max_rotation_step_rad=.005,
    max_translation_total_m=.05, max_rotation_total_rad=math.radians(3),
    damping=1e-5, prior_difference_step=1e-6,
    optimizer='CPU damped Gauss-Newton / Huber IRLS / bounded backtracking',
    correspondence_policy='fixed_initial_static_3D_map_and_reciprocal_multiview',
    tuning='prospective_fixed_untuned')


def validate_geometric_window(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError('geometric_pose_window must be 0 or an integer >= 2')
    if not math.isfinite(float(value)) or int(value) != value or value < 0 or value == 1:
        raise ValueError('geometric_pose_window must be 0 or an integer >= 2')
    return int(value)


@dataclass
class GeometryObservation:
    uid: int
    points_camera: torch.Tensor
    source_w2c: torch.Tensor
    active_w2c: torch.Tensor
    uv: torch.Tensor = None
    depth: torch.Tensor = None
    static_mask: torch.Tensor = None
    intrinsics: tuple = None


def _cpu(value):
    return torch.as_tensor(value).detach().to(device='cpu', dtype=torch.float64).clone()


def observation_from_camera(camera, *, max_points=512):
    depth = _cpu(camera.depth)
    mask = torch.as_tensor(camera.motion_mask).detach().cpu().bool().clone()
    if depth.ndim != 2 or mask.shape != depth.shape or max_points < 1:
        raise ValueError('measured depth/static mask must be matching HW arrays')
    intrinsic = (float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy))
    if not all(math.isfinite(v) for v in intrinsic) or min(intrinsic[:2]) <= 0:
        raise ValueError('camera intrinsics must be finite with positive focal lengths')
    valid = mask & torch.isfinite(depth) & (depth > .01)
    pixels = torch.nonzero(valid)
    pixels = pixels[::max(1, math.ceil(len(pixels)/max_points))]
    uv = pixels[:, [1, 0]].double()
    z = depth[pixels[:, 0], pixels[:, 1]]
    points = torch.stack(((uv[:, 0]-camera.cx)*z/camera.fx,
                          (uv[:, 1]-camera.cy)*z/camera.fy, z), -1)
    return GeometryObservation(int(camera.uid), points, _cpu(camera.source_w2c),
        _cpu(camera.w2c), uv, depth, valid,
        intrinsic)


@torch.no_grad()
def static_map_points(gaussians, *, max_points=100000):
    if max_points < 1:
        raise ValueError('max_map_points must be positive')
    if not gaussians.get_xyz.numel():
        return _cpu(gaussians.get_xyz).reshape(0, 3)
    points = gaussians.get_xyz.detach()[~gaussians.dygs]
    points = points[torch.isfinite(points).all(-1)]
    points = points[::max(1, math.ceil(len(points)/max_points))]
    return _cpu(points)


def _world(points, pose):
    return (points-pose[:3, 3])@pose[:3, :3]


def _skew(points):
    result = np.zeros((len(points), 3, 3), dtype=np.float64)
    result[:, 0, 1], result[:, 0, 2] = -points[:, 2], points[:, 1]
    result[:, 1, 0], result[:, 1, 2] = points[:, 2], -points[:, 0]
    result[:, 2, 0], result[:, 2, 1] = -points[:, 1], points[:, 0]
    return result


def _world_jacobian(points, pose):
    # w2c' = Exp([rho,theta]) @ w2c; d(world point)/d(rho,theta).
    inverse_rotation = pose[:3, :3].T
    translation = np.broadcast_to(-inverse_rotation, (len(points), 3, 3))
    rotation = np.einsum('ij,njk->nik', inverse_rotation, _skew(points))
    return np.concatenate((translation, rotation), -1)


def _increment(pose, delta):
    return SE3_exp(torch.from_numpy(np.asarray(delta).copy())).numpy()@pose


def _visible(observation, target, pose, settings):
    if observation.depth is None:
        return np.ones(len(target), dtype=bool)
    local = target@pose[:3, :3].T+pose[:3, 3]
    fx, fy, cx, cy = observation.intrinsics
    z = local[:, 2]
    uv = np.column_stack((fx*local[:, 0]/np.maximum(z, 1e-12)+cx,
                          fy*local[:, 1]/np.maximum(z, 1e-12)+cy))
    h, w = observation.depth.shape
    valid = np.isfinite(uv).all(-1) & (z > .01)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)
    indices = np.rint(np.nan_to_num(uv)).astype(np.int64)
    indices[:, 0] = indices[:, 0].clip(0, w-1); indices[:, 1] = indices[:, 1].clip(0, h-1)
    measured = observation.depth.numpy()[indices[:, 1], indices[:, 0]]
    valid &= observation.static_mask.numpy()[indices[:, 1], indices[:, 0]]
    valid &= np.abs(z-measured) <= settings['depth_tolerance_m']+settings['depth_tolerance_relative']*measured
    return valid


def optimize_geometric_window(observations, static_points, *, anchor_uid=None,
                              fixed_uids=(), settings=None):
    """Return independent CPU w2c poses and a JSON-safe pose-only journal.

    No GT input exists. Correspondences are selected once from input active
    poses; accepting fewer points cannot improve the fixed-factor objective.
    """
    started = time.perf_counter()
    options = dict(SETTINGS)
    if settings:
        unknown = set(settings)-set(options)
        if unknown:
            raise ValueError(f'unknown geometry settings: {sorted(unknown)}')
        options.update(settings)
    for name, value in options.items():
        if isinstance(SETTINGS[name], (float, int)):
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
    if int(options['iterations']) != options['iterations']:
        raise ValueError('iterations must be an integer')
    for name in ('geometry_sigma_m', 'relative_translation_sigma_m', 'relative_rotation_sigma_rad',
                 'prior_difference_step', 'huber_delta', 'min_correspondences', 'damping'):
        if not options[name] > 0:
            raise ValueError(f'{name} must be positive')
    views = list(observations)
    if len({v.uid for v in views}) != len(views):
        raise ValueError('geometry observations must have distinct frame IDs')
    poses = {int(v.uid): _cpu(v.active_w2c).numpy() for v in views}
    sources = {int(v.uid): _cpu(v.source_w2c).numpy() for v in views}
    points = {int(v.uid): _cpu(v.points_camera).numpy() for v in views}
    for v in views:
        if points[v.uid].ndim != 2 or points[v.uid].shape[1] != 3:
            raise ValueError('points_camera must be Nx3')
        if poses[v.uid].shape != (4, 4) or sources[v.uid].shape != (4, 4):
            raise ValueError('source/active poses must be 4x4 w2c matrices')
    report = dict(status='fallback', fallback=None, accepted_steps=0, iterations=0,
        objective_initial=None, objective_final=None, max_translation_gradient=0.,
        max_rotation_gradient=0., map_correspondences=0, pair_correspondences=0,
        relative_edges=0, map_points=0, settings=options, per_camera={},
        map_frozen=True, source_poses_unchanged=True,
        pose_scope='provided_mapping_cameras_only', anchor_uid=anchor_uid)
    for v in views:
        report['per_camera'][str(v.uid)] = dict(support=0, fixed=False, fallback=None,
            source_w2c=sources[v.uid].tolist() if np.isfinite(sources[v.uid]).all() else None,
            active_w2c_before=poses[v.uid].tolist() if np.isfinite(poses[v.uid]).all() else None)

    def finish():
        for uid, pose in poses.items():
            report['per_camera'][str(uid)]['active_w2c_after'] = pose.tolist() if np.isfinite(pose).all() else None
        report['seconds'] = report['cpu_geometry_seconds'] = time.perf_counter()-started
        return {uid: torch.from_numpy(value.copy()) for uid, value in poses.items()}, report

    if not options['iterations']:
        report['status'] = 'disabled'
        return finish()
    if any(not np.isfinite(p).all() for p in (*poses.values(), *sources.values())):
        report['fallback'] = 'nonfinite_input_pose'
        return finish()
    if any(not np.allclose(p[:3,:3].T@p[:3,:3], np.eye(3), atol=1e-3)
           or np.linalg.det(p[:3,:3]) < .999 or not np.allclose(p[3], [0,0,0,1])
           for p in (*poses.values(), *sources.values())):
        report['fallback'] = 'invalid_input_SE3'
        return finish()
    static = _cpu(static_points).numpy()
    if static.ndim != 2 or static.shape[1] != 3:
        raise ValueError('static_points must be Nx3')
    static = static[np.isfinite(static).all(-1)]
    report['map_points'] = len(static)
    if not len(static):
        report['fallback'] = 'no_static_map'
        return finish()
    tree = cKDTree(static)
    fixed = set(fixed_uids) | ({anchor_uid} if anchor_uid is not None else set())
    factors = []
    supported = []
    worlds = {}
    for v in views:
        uid = v.uid
        points[uid] = points[uid][np.isfinite(points[uid]).all(-1) & (points[uid][:, 2] > .01)]
        worlds[uid] = _world(points[uid], poses[uid])
        distance, index = tree.query(worlds[uid], k=1)
        target = static[index]
        valid = (distance <= options['max_map_distance_m']) & _visible(v, target, poses[uid], options)
        count = int(valid.sum())
        report['per_camera'][str(uid)]['support'] = count
        if count < options['min_correspondences']:
            fixed.add(uid)
            report['per_camera'][str(uid)]['fallback'] = 'insufficient_static_correspondences'
            continue
        eigenvalues = np.linalg.eigvalsh(np.cov(points[uid][valid].T))
        report['per_camera'][str(uid)]['scatter_eigenvalues_m2'] = eigenvalues.tolist()
        if eigenvalues[1] < 1e-6:
            fixed.add(uid)
            report['per_camera'][str(uid)]['fallback'] = 'degenerate_static_support'
            continue
        supported.append(uid)
        factors.append((uid, points[uid][valid], None, target[valid], 1.))
        report['map_correspondences'] += count
    for left, right in zip(views[:-1], views[1:]):
        a, b = left.uid, right.uid
        if a not in supported or b not in supported:
            continue
        distance, index = cKDTree(worlds[b]).query(worlds[a], k=1)
        reverse = cKDTree(worlds[a]).query(worlds[b], k=1)[1]
        valid = (distance <= options['max_pair_distance_m']) & (reverse[index] == np.arange(len(index)))
        if int(valid.sum()) >= options['min_correspondences']:
            factors.append((a, points[a][valid], b, points[b][index[valid]], options['pair_weight']))
            report['pair_correspondences'] += int(valid.sum())
    free = [v.uid for v in views if v.uid not in fixed]
    for uid in poses:
        report['per_camera'][str(uid)]['fixed'] = uid in fixed
    if not free:
        report['fallback'] = 'no_supported_free_camera'
        return finish()
    columns = {uid: slice(6*i, 6*i+6) for i, uid in enumerate(free)}
    edges = [(a.uid, b.uid, sources[b.uid]@np.linalg.inv(sources[a.uid]))
             for a, b in zip(views[:-1], views[1:])
             if a.uid in supported and b.uid in supported and (a.uid in free or b.uid in free)]
    report['relative_edges'] = len(edges)

    def prior(current):
        values = []
        for a, b, target in edges:
            error = current[b]@np.linalg.inv(current[a])@np.linalg.inv(target)
            values.extend(error[:3, 3]/options['relative_translation_sigma_m'])
            values.extend(((error[:3, :3]-np.eye(3))/(math.sqrt(2)*options['relative_rotation_sigma_rad'])).ravel())
        return np.asarray(values)

    def system(current, jacobian):
        residuals, matrices, objective = [], [], 0.
        for a, local_a, b, target, weight in factors:
            value = _world(local_a, current[a])-(_world(target, current[b]) if b is not None else target)
            value /= options['geometry_sigma_m']
            norm = np.linalg.norm(value, axis=1)
            delta = options['huber_delta']
            objective += weight*np.where(norm <= delta, .5*norm**2, delta*(norm-.5*delta)).mean()
            scale = np.sqrt(weight/len(value)*np.minimum(1., delta/np.maximum(norm, 1e-12)))
            residuals.append((value*scale[:, None]).ravel())
            if jacobian:
                matrix = np.zeros((len(value), 3, 6*len(free)))
                if a in columns:
                    matrix[:, :, columns[a]] = _world_jacobian(local_a, current[a])/options['geometry_sigma_m']
                if b in columns:
                    matrix[:, :, columns[b]] = -_world_jacobian(target, current[b])/options['geometry_sigma_m']
                matrices.append((matrix*scale[:, None, None]).reshape(-1, 6*len(free)))
        if edges and options['relative_prior_weight']:
            residual = prior(current)
            weight = math.sqrt(options['relative_prior_weight'])
            objective += .5*options['relative_prior_weight']*float(residual@residual)
            residuals.append(weight*residual)
            if jacobian:
                matrix = np.zeros((len(residual), 6*len(free)))
                h = options['prior_difference_step']
                for uid, span in columns.items():
                    for k in range(6):
                        step = np.zeros(6); step[k] = h
                        plus, minus = dict(current), dict(current)
                        plus[uid], minus[uid] = _increment(current[uid], step), _increment(current[uid], -step)
                        matrix[:, span.start+k] = (prior(plus)-prior(minus))/(2*h)
                matrices.append(weight*matrix)
        return objective, np.concatenate(residuals), np.concatenate(matrices) if jacobian else None

    initial, _, _ = system(poses, False)
    if not math.isfinite(initial):
        report['fallback'] = 'nonfinite_initial_geometry'
        return finish()
    report['objective_initial'] = report['objective_final'] = float(initial)
    report['status'] = 'unchanged'
    for iteration in range(int(options['iterations'])):
        objective, residual, matrix = system(poses, True)
        report['iterations'] = iteration+1
        gradient = matrix.T@residual
        if not np.isfinite(gradient).all() or not np.isfinite(matrix).all():
            report['fallback'] = 'nonfinite_geometry_system'
            break
        for span in columns.values():
            report['max_translation_gradient'] = max(report['max_translation_gradient'], float(np.linalg.norm(gradient[span][:3])))
            report['max_rotation_gradient'] = max(report['max_rotation_gradient'], float(np.linalg.norm(gradient[span][3:])))
        if np.linalg.norm(gradient) < 1e-10:
            break
        normal = matrix.T@matrix
        step = -np.linalg.solve(normal+options['damping']*np.eye(len(gradient)), gradient)
        for span in columns.values():
            for part, limit in ((slice(span.start, span.start+3), options['max_translation_step_m']),
                                (slice(span.start+3, span.stop), options['max_rotation_step_rad'])):
                step[part] *= min(1., limit/max(np.linalg.norm(step[part]), 1e-12))
        accepted = False
        for scale in (1., .5, .25, .125, .0625, .03125):
            candidate = dict(poses)
            bounded = True
            for uid, span in columns.items():
                value = _increment(poses[uid], scale*step[span])
                relative = value[:3, :3]@sources[uid][:3, :3].T
                angle = np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))
                shift = np.linalg.inv(value)[:3, 3]-np.linalg.inv(sources[uid])[:3, 3]
                bounded &= bool(np.isfinite(value).all() and np.linalg.norm(shift) <= options['max_translation_total_m'] and angle <= options['max_rotation_total_rad'])
                candidate[uid] = value
            if not bounded:
                continue
            cost, _, _ = system(candidate, False)
            if math.isfinite(cost) and cost < objective-1e-12:
                poses = candidate
                report['objective_final'] = float(cost)
                report['accepted_steps'] += 1
                accepted = True
                break
        if not accepted:
            break
    if report['accepted_steps']:
        report['status'] = 'optimized'
    return finish()
