"""Uncertain observations are reconstructed, not suppressed out of the scene.

Native static mapping remains the caller. This class owns only dynamic
parameters, measured observations and backend-only RAFT supervision.
"""
import json
import os
import time
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict

import torch
import torch.nn.functional as F

from .u2d_flow import FlowEstimator
from .u2d_geometry import split_observation, project, unproject, sample, scene_flow_pairs, tcw
from .u2d_objective import mapping_terms, flow_term
from .u2d_model import DynamicCloud
from src.flow_droid.rendering.u2d_renderer import render_scene, render_motion, static_state


def snapshot_camera(view):
    names = ('R', 'T', 'fx', 'fy', 'cx', 'cy', 'FoVx', 'FoVy', 'image_width',
             'image_height', 'world_view_transform', 'full_proj_transform',
             'projection_matrix', 'camera_center', 'cam_rot_delta', 'cam_trans_delta',
             'exposure_a', 'exposure_b')
    return SimpleNamespace(**{name: (getattr(view, name).detach().clone()
                            if torch.is_tensor(getattr(view, name)) else getattr(view, name))
                            for name in names})


class U2DBackend:
    def __init__(self, config, device, output, *, flow_estimator=None):
        self.config = dict(config)
        self.device = torch.device(device)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / 'dynamic.jsonl'
        if self.log_path.exists():
            raise FileExistsError(f'dynamic archive already exists: {self.log_path}')
        self.iterations = int(config.get('iterations', 20))
        if self.iterations < 1:
            raise ValueError('dynamic iterations must be positive')
        self.cloud = DynamicCloud(device=device, max_points=int(config.get('max_points', 50000)),
                                  fourier_k=int(config.get('fourier_k', 4)))
        self.cloud.flow4d_rates = True
        self.flow = flow_estimator if flow_estimator is not None else FlowEstimator(
            config.get('raft_weights', 'pretrained/raft-things.pth'), device,
            scale=float(config.get('flow_scale', .5)), iterations=int(config.get('flow_iterations', 12)))
        self.background = torch.zeros(3, device=self.device)
        self.pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False)
        self.previous = None
        self.poses, self.cameras = {}, {}
        self.prepared, self.support = {}, {}
        self.masks = {}
        self.last_static = None
        self.observations, self.edges = {}, {}
        self.iteration_count = 0
        self.rng = torch.Generator().manual_seed(int(config.get('seed', 43)))
        root = Path(__file__).resolve().parents[3]
        try:
            self.source_commit = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            self.source_commit = None
        sources = list((root/'src/flow_droid').rglob('u2d_*.py'))
        sources += [root/'run.py', root/'src/mapper.py', root/'src/slam.py']
        self.source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(sources)}

    def revise_camera(self, frame, camera):
        if frame in self.poses:
            new = tcw(camera, self.device)
            if not torch.allclose(self.poses[frame], new, atol=1e-7, rtol=0):
                observed = self.support.get(frame, torch.zeros(0, dtype=torch.bool, device=self.device))
                self.cloud.revise_camera(frame, self.poses[frame], new, observed)
                if self.previous is not None and self.previous['frame'] == frame:
                    self.previous['camera'] = snapshot_camera(camera)
                self.poses[frame] = new.detach().clone()
                self.cameras[frame] = snapshot_camera(camera)

    def refresh_exposures(self, viewpoints):
        """Consume native window exposure updates without giving gradients back."""
        for view in viewpoints:
            camera = self.cameras.get(view._u2d_frame_id)
            if camera is not None:
                camera.exposure_a = view.exposure_a.detach().clone()
                camera.exposure_b = view.exposure_b.detach().clone()

    @torch.no_grad()
    def owned_pixels(self, camera, depth, frame=None):
        """Exclude only depth-consistent current dynamic surfaces from births.

        A background surface behind an occluder is not owned by the occluder.
        Once the object leaves, the pixel can become static again.
        """
        occupied = torch.zeros_like(depth, dtype=torch.bool)
        if not len(self.cloud):
            return occupied
        state = self.cloud.state(max(self.cloud.times) if frame is None else frame)
        uv, z = project(state['xyz'], camera)
        h, w = depth.shape
        valid = (torch.isfinite(uv).all(-1) & (z > 0) & (uv[:, 0] >= 0)
                 & (uv[:, 0] <= w-1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1)
                 & (state['opacity'][:, 0] > .01))
        measured = sample(depth, uv)[:, 0]
        valid &= torch.isfinite(measured) & (measured > 0) & ((z-measured).abs() < .03+.01*measured)
        indices = uv[valid].round().long()
        # Depth is rechecked AFTER footprint expansion, so foreground ownership
        # cannot spill over a depth discontinuity onto newly exposed background.
        zmap = torch.full_like(depth, float('inf'))
        flat = indices[:, 1]*w+indices[:, 0]
        zmap.flatten().scatter_reduce_(0, flat, z[valid], reduce='amin', include_self=True)
        near = -F.max_pool2d(-zmap[None, None], 5, 1, 2)[0, 0]
        return (torch.isfinite(near) & torch.isfinite(depth) & (depth > 0)
                & ((near-depth).abs() <= .03+.01*depth))

    def _birth(self, frame, view, depth, candidate, rgb):
        valid = candidate & ~self.owned_pixels(view, depth, frame)
        pixels = torch.nonzero(valid, as_tuple=False)
        stride = max(1, int(self.config.get('birth_stride', 4)))
        pixels = pixels[::stride][:int(self.config.get('max_birth', 2000))]
        if not len(pixels):
            return 0
        uv = pixels[:, [1, 0]].float()
        z = depth[pixels[:, 0], pixels[:, 1]]
        points = unproject(uv, z, view)
        colors = rgb[:, pixels[:, 0], pixels[:, 1]].T
        scales = (z/view.fx * max(1., stride**.5))[:, None].expand(-1, 3).clamp(1e-4, .1)
        return self.cloud.append(points, colors, scales, frame=frame, anchor=frame)

    def _photometric(self, frame, view, depth, rgb, mask, static):
        prediction = render_scene(view, static, self.cloud, frame, self.pipe, self.background)
        corrected = view.exposure_a.exp()*prediction['render']+view.exposure_b
        color = (corrected[:, mask]-rgb[:, mask]).abs().mean()
        expected_depth = prediction['depth'].reshape_as(depth)/prediction['opacity'].reshape_as(depth).clamp_min(1e-6)
        geometry = (expected_depth[mask]-depth[mask]).abs().mean()
        coverage = (1-prediction['opacity'].reshape_as(depth)[mask]).mean()
        return color, geometry, coverage

    @torch.no_grad()
    def _window(self, frame):
        """Newest three plus up to five overlapping older views (Flow4D)."""
        ids = sorted((key for key in self.observations if key <= frame), reverse=True)
        size = int(self.config.get('window_size', 8))
        recent = ids[:min(3, size)]
        if len(ids) <= len(recent):
            return recent
        obs = self.observations[frame]
        depth = obs['depth'].to(self.device)
        pixels = torch.nonzero(torch.isfinite(depth) & (depth > 0), as_tuple=False)
        pixels = pixels[::max(1, len(pixels)//1600)][:1600]
        if not len(pixels):
            return recent
        points = unproject(pixels[:, [1, 0]].float(), depth[pixels[:, 0], pixels[:, 1]], self.cameras[frame])
        overlap = []
        for key in ids[len(recent):]:
            camera = self.cameras[key]
            uv, z = project(points, camera)
            edge = min(20, camera.image_width//8, camera.image_height//8)
            inside = ((z > 0) & (uv[:, 0] > edge) & (uv[:, 0] < camera.image_width-edge)
                      & (uv[:, 1] > edge) & (uv[:, 1] < camera.image_height-edge))
            if bool(inside.any()):
                overlap.append(key)
        order = torch.randperm(len(overlap), generator=self.rng).tolist()
        return recent+[overlap[index] for index in order[:size-len(recent)]]

    def _remap_support(self, rows):
        for frame, support in self.support.items():
            padded = torch.zeros(int(rows.max())+1 if len(rows) else 0,
                                 dtype=torch.bool, device=self.device)
            count = min(len(padded), len(support))
            padded[:count] = support[:count]
            self.support[frame] = padded[rows]

    @torch.no_grad()
    def _save_images(self, frame, static, observation):
        """Reconstruction artifacts, not an additional viewer or render loop."""
        if not self.config.get('save_images', True):
            return
        from PIL import Image
        import numpy as np
        folder = self.output/'renders'
        folder.mkdir(exist_ok=True)
        view = self.cameras[frame]
        for mode in ('static', 'dynamic', 'joint'):
            result = render_scene(view, static, self.cloud, frame, self.pipe, self.background, mode)
            image = (view.exposure_a.exp()*result['render']+view.exposure_b).clamp(0, 1)
            Image.fromarray((image.permute(1, 2, 0).cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_{mode}.png')
            # Float meters, preserving both renderer accumulation and expected depth.
            alpha = result['opacity'].clamp_min(1e-6)
            np.savez_compressed(folder/f'{frame:06d}_{mode}_depth.npz',
                                accumulated=result['depth'].cpu().numpy(),
                                expected=(result['depth']/alpha).cpu().numpy(),
                                opacity=result['opacity'].cpu().numpy())
        Image.fromarray((observation['candidate'].cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_candidate.png')
        result = render_scene(view, static, self.cloud, frame, self.pipe, self.background, 'dynamic')
        Image.fromarray((result['opacity'][0].clamp(0, 1).cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_dynamic_alpha.png')

    def prepare(self, frame, timestamp, viewpoint, depth, uncertainty):
        """Propagate motion/ownership BEFORE native static birth and training."""
        started = time.perf_counter()
        frame = int(frame)
        if frame in self.prepared:
            return
        if frame in self.cloud.times:
            raise ValueError('dynamic observation already processed')
        view = snapshot_camera(viewpoint)
        depth = depth.detach().to(self.device).float().clone()
        rgb = viewpoint.original_image.detach().to(self.device).float().clone()
        _, candidate = split_observation(uncertainty.detach().to(self.device), depth,
                                         float(self.config.get('u_threshold', .7)))
        self.cloud.begin_frame(frame, timestamp)
        self.poses[frame], self.cameras[frame] = tcw(view), view
        previous = self.previous
        pair_data = None
        dense = []
        if previous is not None:
            forward = self.flow(previous['rgb'], rgb)
            backward = self.flow(rgb, previous['rgb'])
            if len(self.cloud):
                first = self.cloud.state(previous['frame'], detach_offsets=True)['xyz']
                pair_data = scene_flow_pairs(first, previous['camera'], view,
                                             previous['depth'], depth, forward, backward)
                pair_data['valid'] &= self.cloud.birth <= previous['frame']
                with torch.no_grad():
                    keep = pair_data['valid']
                    self.cloud.offsets[str(frame)][keep] = pair_data['target'][keep]-self.cloud.reference[keep]
            candidate |= self.owned_pixels(view, depth, frame)
            for obs, target_camera, target_depth, flow, reverse, target_frame in (
                (previous, view, depth, forward, backward, frame),
                ({'camera': view, 'depth': depth, 'candidate': candidate, 'frame': frame},
                 previous['camera'], previous['depth'], backward, forward, previous['frame'])):
                h, w = obs['depth'].shape
                yy, xx = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing='ij')
                uv = torch.stack((xx, yy), -1).reshape(-1, 2).float()
                xyz = unproject(uv, obs['depth'].flatten().nan_to_num(), obs['camera'])
                valid = scene_flow_pairs(xyz, obs['camera'], target_camera, obs['depth'], target_depth, flow, reverse)['valid'].reshape(h, w)
                valid &= obs['candidate']
                dense.append((obs['camera'], target_camera, obs['frame'], target_frame,
                              flow, valid, obs['depth'], target_depth))
        candidate |= self.owned_pixels(view, depth, frame)
        born = self._birth(frame, view, depth, candidate, rgb)
        mask = candidate & torch.isfinite(depth) & (depth > 0)
        supported = torch.zeros(len(self.cloud), dtype=torch.bool, device=self.device)
        if pair_data is not None:
            supported[:len(pair_data['valid'])] = pair_data['valid']
        if born:
            supported[-born:] = True
        self.support[frame] = supported
        self.masks[frame] = mask.cpu()
        self.prepared[frame] = (view, depth, rgb, mask, previous, pair_data, dense,
                                born, time.perf_counter()-started)
        self.previous = {'frame': frame, 'camera': view, 'depth': depth,
                         'rgb': rgb, 'candidate': mask}

    def update(self, frame, timestamp, viewpoint, depth, uncertainty, static):
        self.prepare(frame, timestamp, viewpoint, depth, uncertainty)
        started = time.perf_counter()
        view, depth, rgb, mask, previous, pair_data, dense, born, prepare_seconds = self.prepared.pop(frame)
        # Static exposure optimization may have completed since prepare().
        view.exposure_a = viewpoint.exposure_a.detach().clone()
        view.exposure_b = viewpoint.exposure_b.detach().clone()
        self.cameras[frame] = view
        self.observations[frame] = {'rgb': rgb.cpu(), 'depth': depth.cpu(), 'candidate': mask.cpu()}
        # Closest previous keyframe, cached once. Keep archival images/flow on
        # CPU; the active cache below has a fixed upper bound.
        self.edges[frame] = [(source, target, observed.cpu(), valid.cpu())
                              for _, _, source, target, observed, valid, _, _ in dense]
        window = self._window(frame)
        historical = sorted(set(self.observations)-set(window))
        initialization = len(self.observations) == 1
        budget = int(self.config.get('init_iterations', self.iterations)) if initialization else self.iterations
        values, count, flow_iterations, flow_pixels = {}, 0, 0, 0
        history_used = set()
        topology = {'cloned': 0, 'split': 0, 'pruned': 0}
        cache = OrderedDict()

        def observation(key):
            if key not in cache:
                cache[key] = {name: value.to(self.device) for name, value in self.observations[key].items()}
                if len(cache) > 2*int(self.config.get('window_size', 8))+4:
                    cache.popitem(last=False)
            cache.move_to_end(key)
            return cache[key]

        initial_rgb = initial_depth = None
        if len(self.cloud):
            if bool(mask.any()):
                with torch.no_grad():
                    color, geometry, _ = self._photometric(frame, view, depth, rgb, mask, static)
                    initial_rgb, initial_depth = float(color), float(geometry)
            for iteration in range(budget):
                self.cloud.optimizer.zero_grad(set_to_none=True)
                emphasize = not initialization and iteration < budget/2
                motion_stage = not initialization and not emphasize
                order = torch.randperm(len(historical), generator=self.rng).tolist()[:2]
                history = [historical[index] for index in order]
                history_used.update(history)
                terms, packages = {}, []
                iteration_pixels = 0
                seen_edges = set()
                for key in window+history:
                    obs, camera = observation(key), self.cameras[key]
                    package = render_scene(camera, static, self.cloud, key, self.pipe, self.background)
                    packages.append(package)
                    corrected = camera.exposure_a.exp()*package['render']+camera.exposure_b
                    for name, value in mapping_terms(corrected, package['depth'], obs['rgb'],
                                                     obs['depth'], obs['candidate'],
                                                     emphasize=emphasize,
                                                     alpha=float(self.config.get('alpha', .9))).items():
                        terms[name] = terms.get(name, 0.)+value
                    if motion_stage and key in window and float(self.config.get('mask_weight', .01)) > 0:
                        dynamic = render_scene(camera, None, self.cloud, key, self.pipe, self.background, 'dynamic')
                        silhouette = dynamic['opacity'].clamp(1e-6, 1-1e-6)
                        value = F.binary_cross_entropy(silhouette.reshape_as(obs['depth']), obs['candidate'].float())
                        terms['mask_loss'] = terms.get('mask_loss', 0.)+float(self.config.get('mask_weight', .01))*value
                    if not motion_stage:
                        continue
                    for source, target, observed, valid in self.edges.get(key, []):
                        edge = (source, target)
                        if edge in seen_edges or source not in self.observations or target not in self.observations:
                            continue
                        seen_edges.add(edge)
                        if not bool(valid.any()):
                            continue
                        a, b = observation(source), observation(target)
                        predicted = render_motion(self.cameras[source], self.cameras[target], self.cloud,
                                                  source, target, self.background,
                                                  source_depth=a['depth'], target_depth=b['depth'],
                                                  static=static, flow4d=True)['flow']
                        value = flow_term(predicted, observed.to(self.device), valid.to(self.device))
                        terms['flow_loss'] = terms.get('flow_loss', 0.)+float(self.config.get('flow_weight', 3.))*value
                        iteration_pixels += int(valid.sum())
                scales = self.cloud.state(frame)['scale']
                terms['isotropic_loss'] = 10.*(scales-scales.mean(-1, keepdim=True)).abs().mean()
                total = sum(terms.values())
                if not torch.isfinite(total):
                    raise RuntimeError('non-finite dynamic objective')
                total.backward()
                static_count = len(static.get_xyz) if static is not None else 0
                for package in packages:
                    self.cloud.accumulate(package, static_count)
                self.cloud.optimizer.step()
                self.iteration_count += 1
                every = int(self.config.get('init_gaussian_update', 100) if initialization
                            else self.config.get('gaussian_update_every', 150))
                offset = 0 if initialization else int(self.config.get('gaussian_update_offset', 50))
                schedule = iteration if initialization else self.iteration_count
                if schedule % every == offset:
                    rows, change = self.cloud.densify_and_prune(
                        float(self.config.get('densify_grad_threshold', .0002)),
                        float(self.config.get('init_min_opacity', .005) if initialization else self.config.get('min_opacity', .4)),
                        float(self.config.get('init_gaussian_extent', 30.) if initialization else self.config.get('gaussian_extent', 1.)),
                        None if initialization else float(self.config.get('size_threshold', 20.)), generator=self.rng)
                    self._remap_support(rows)
                    for name in topology:
                        topology[name] += change[name]
                values = {key: float(value.detach()) for key, value in terms.items()}
                values['loss'] = float(total.detach())
                count += 1
                flow_iterations += int(motion_stage)
                flow_pixels = max(flow_pixels, iteration_pixels)
                if not len(self.cloud):
                    break
        self.last_static = static
        final_rgb = final_depth = None
        if count and bool(mask.any()):
            with torch.no_grad():
                color, geometry, _ = self._photometric(frame, view, depth, rgb, mask, static)
                final_rgb, final_depth = float(color), float(geometry)
        result = dict(frame_id=frame, sensor_time=float(timestamp), candidates=int(mask.sum()),
                      dynamic_count=len(self.cloud), born=born, iterations=count,
                      workflow='flow4d-offset-window-v1', window_frames=window,
                      initialization=initialization,
                      history_frames=sorted(history_used), rgbd_iterations=count,
                      flow_iterations=flow_iterations, topology=topology,
                      global_iteration=self.iteration_count,
                      pairs=int(pair_data['valid'].sum()) if pair_data is not None else 0,
                      flow_pixels=flow_pixels,
                      prepare_seconds=prepare_seconds,
                      seconds=time.perf_counter()-started+prepare_seconds,
                      rgb_loss_start=initial_rgb, rgb_loss_end=final_rgb,
                      depth_l1_start=initial_depth, depth_l1_end=final_depth,
                      objective_phase='last_pre_step',
                      process_peak_cuda_bytes=(torch.cuda.max_memory_allocated(self.device)
                                               if self.device.type == 'cuda' else None),
                      capacity_saturated=len(self.cloud) >= self.cloud.max_points, **values)
        with self.log_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(result, allow_nan=False)+'\n')
        self._save_images(frame, static, observation(frame))
        return result

    def save(self):
        payload = {'schema': 'u2d-flow4d.v2', 'config': self.config,
                   'source_commit': self.source_commit, 'source_hashes': self.source_hashes,
                   'model': {'max_points': self.cloud.max_points, 'fourier_k': self.cloud.k,
                             'time_scale': self.cloud.time_scale},
                   'state': {name: value.detach().cpu() for name, value in self.cloud.state_dict().items()},
                   'times': self.cloud.times, 'next_id': self.cloud.next_id,
                   'flow4d_rates': self.cloud.flow4d_rates,
                   'global_iteration': self.iteration_count,
                   'sampler_rng': self.rng.get_state(),
                   'optimizer': self.cloud.optimizer.state_dict() if self.cloud.optimizer else None,
                   'raft_sha256': getattr(self.flow, 'weight_sha256', None),
                   'poses': {frame: matrix.cpu() for frame, matrix in self.poses.items()}}
        payload['cameras'] = {frame: {name: value.detach().cpu() if torch.is_tensor(value) else value
                                      for name, value in vars(camera).items()}
                               for frame, camera in self.cameras.items()}
        payload['candidate_masks'] = self.masks
        payload['observation_support'] = self.support
        if self.last_static is not None:
            payload['static'] = {key: value.cpu() for key, value in static_state(self.last_static).items()}
        path = self.output / 'dynamic_gaussians.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(payload, temporary)
        os.replace(temporary, path)
