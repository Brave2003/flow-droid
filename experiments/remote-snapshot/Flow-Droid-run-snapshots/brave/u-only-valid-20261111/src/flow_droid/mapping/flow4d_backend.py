"""DROID observations into the original shared Flow4D offset/GMM map.

The backend owns all static/dynamic Gaussian parameters and exposure. Poses
and frontend uncertainty are consumed one-way. See reference/SOURCE.md.
"""
import copy
import hashlib
import json
import time
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .reference.gaussian_model import GaussianModel
from .reference.mapping import ReferenceMapping
from .reference.renderer import render, render_flow
from .u2d_flow import FlowEstimator
from .u2d_geometry import project, unproject, tcw, sample
from .photometric import ExposureOptimizer, observed_image, masked_psnr
from .temporal import validate_fourier_profile, apply_fourier_profile
from .nonrigid_evidence import (initialize_camera_evidence, update_camera_uncertainty,
                                 refresh_camera_evidence, clear_camera_evidence, motion_known, motion_static, motion_dynamic)
from .efficiency import TensorLRU, WorkStats, sparse_projection_loss, ContributionFilter
from .map_geometry import (SparseGeometry, redundant_pixels, pixel_scales,
                           surface_birth_parameters, validate_surface_thickness)
from .prebirth_pose import (refine_prebirth_pose, validate_prebirth_iterations,
                            validate_relative_prior_weight, relative_pose_prediction)
from .geometric_pose_window import validate_geometric_window
from .mask_source import configure_mask_source, external_static_mask


def static_motion_mask(uncertainty, shape, threshold=.7):
    u = uncertainty.detach().float().squeeze()
    if tuple(u.shape) != tuple(shape):
        u = F.interpolate(u[None,None], shape, mode='bilinear', align_corners=False)[0,0]
    return torch.isfinite(u) & (u <= threshold)


def known_uncertainty_mask(uncertainty, shape):
    u = uncertainty.detach().float().squeeze()
    if tuple(u.shape) != tuple(shape):
        u = F.interpolate(u[None, None], shape, mode='bilinear', align_corners=False)[0, 0]
    return torch.isfinite(u)


class FlowCamera(SimpleNamespace):
    def device_image(self):
        cache=self.backend.image_gpu_cache
        cached=cache.get(self.uid) if cache is not None else None
        if cached is not None:return cached[0]
        image=self.original_image.to(self.backend.device)
        if cache is not None:cache.put(self.uid,(image,))
        return image

    def generate_flow(self, image, image_last, ds=1, return_full=False):
        # Reference Camera.generate_flow returns last->current, current->last.
        previous=self.backend.find_closest_keyframe(self.uid)
        key=(self.uid,previous)
        gpu_key=(*key,ds)
        cached=self.backend.flow_gpu_cache.get(gpu_key) if self.backend.flow_gpu_cache else None
        if cached is not None:
            return cached
        if key not in self.backend.flow_cache:
            if self.backend.work_stats:self.backend.work_stats.counts['flow_network_calls']+=2
            self.backend.flow_cache[key] = (
                self.backend.flow(image_last, image).cpu(),
                self.backend.flow(image, image_last).cpu())
        pair = self.backend.flow_cache[key]
        result = []
        for value in pair:
            if self.backend.work_stats:self.backend.work_stats.counts['flow_upload_bytes']+=value.numel()*value.element_size()
            value = value.to(self.backend.device)
            h,w = value.shape[-2:]
            value = value*value.new_tensor([2./w,2./h])[:,None,None]
            if ds != 1:
                value = F.interpolate(value[None], scale_factor=1/ds, mode='bilinear', align_corners=False)[0]
            result.append(value.permute(1,2,0))
        result=tuple(result)
        if self.backend.flow_gpu_cache is not None:
            self.backend.flow_gpu_cache.put(gpu_key,result)
        return result

    @torch.no_grad()
    def update_RT(self, rotation, translation):
        self.R = rotation.to(device=self.backend.device)
        self.T = translation.to(device=self.backend.device)
        world_view = torch.eye(4, device=self.backend.device, dtype=self.R.dtype)
        world_view[:3, :3] = self.R
        world_view[:3, 3] = self.T
        self.world_view_transform = world_view.T.contiguous()
        self.full_proj_transform = self.world_view_transform @ self.projection_matrix
        self.camera_center = torch.linalg.inv(self.world_view_transform)[3, :3]
        self.w2c = world_view.clone()


class Flow4DBackend(ReferenceMapping):
    def __init__(self, options, device, output, *, nframes, flow_estimator=None):
        options = dict(options)
        configure_mask_source(options)
        from .u2d_runtime import validate_flow4d_refinement
        validate_flow4d_refinement(options)
        validate_fourier_profile(options)
        self.options = dict(options)
        self.nonrigid_evidence = bool(options.get('nonrigid_evidence', False))
        self.bidirectional_score = bool(options.get('bidirectional_score', False))
        self.temporal_motion_support = bool(options.get('temporal_motion_support', False))
        self.flow_validity_masking = bool(options.get('flow_validity_masking', self.temporal_motion_support))
        if self.temporal_motion_support and (not self.nonrigid_evidence or self.bidirectional_score):
            raise ValueError('temporal_motion_support requires nonrigid_evidence and excludes bidirectional_score')
        if self.bidirectional_score and not self.nonrigid_evidence:
            raise ValueError('bidirectional_score requires nonrigid_evidence')
        self.surface_birth = bool(options.get('surface_birth',False))
        self.surface_thickness_ratio = validate_surface_thickness(options.get('surface_thickness_ratio',.25))
        if self.surface_birth and options.get('birth_pixel_scale',False):
            raise ValueError('surface_birth and birth_pixel_scale require separate ablations')
        self.persistent_exposure = bool(options.get('persistent_exposure',False))
        self.refine_exposure = bool(options.get('refine_exposure',False))
        self.pose_window = int(options.get('pose_window',0))
        if self.pose_window < 0:
            raise ValueError('pose_window must be nonnegative')
        self.prebirth_pose_iterations = validate_prebirth_iterations(options.get('prebirth_pose_iterations',0))
        validate_relative_prior_weight(options.get('prebirth_pose_relative_prior_weight',0.))
        self.geometric_pose_window = validate_geometric_window(options.get('geometric_pose_window',0))
        if self.geometric_pose_window and self.temporal_motion_support:
            raise ValueError('geometric_pose_window is incompatible with temporal_motion_support')
        if self.geometric_pose_window and (self.pose_window or self.prebirth_pose_iterations
                                          or options.get('pose_feedback',False)):
            raise ValueError('geometric_pose_window requires pose_window/prebirth/pose_feedback disabled')
        self.refinement_completed = False
        self.isotropic_weight = float(options.get('isotropic_weight',10.))
        if not np.isfinite(float(options.get('online_dssim_weight',0.))) or not 0 <= float(options.get('online_dssim_weight',0.)) <= 1:
            raise ValueError('online_dssim_weight must be finite and between zero and one')
        if options.get('geometry_depth','accumulated') not in ('accumulated','expected'):
            raise ValueError('geometry_depth must be accumulated or expected')
        for name in ('dense_flow_every','sparse_flow_points'):
            if int(options.get(name,4 if name=='dense_flow_every' else 2048))<1:
                raise ValueError(f'{name} must be positive')
        for name in ('flow_cache_mb','image_cache_mb','view_limit','history_views','refine_view_limit','mapping_seconds','plane_weight','rigidity_weight'):
            if not np.isfinite(float(options.get(name,0))) or float(options.get(name,0))<0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not np.isfinite(self.isotropic_weight) or self.isotropic_weight<0:
            raise ValueError('isotropic_weight must be finite and nonnegative')
        if self.refine_exposure and not self.persistent_exposure:
            raise ValueError('consistent refinement requires persistent exposure state')
        self.exposure_state = ExposureOptimizer() if self.persistent_exposure else None
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('original Flow4D renderer requires CUDA')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output/'mapping.jsonl').exists():
            raise FileExistsError('refusing to overwrite a Flow4D archive')
        self.config = yaml.safe_load((Path(__file__).parent/'reference/bonn.yaml').read_text())
        if options.get('temporal_model','gmm') not in ('gmm','fourier'):
            raise ValueError('temporal_model must be gmm or fourier')
        self.config['model_params'].update(temporal_model=options.get('temporal_model','gmm'),
                                          fourier_order=int(options.get('fourier_order',2)),
                                          fourier_opacity_bias=float(options.get('fourier_opacity_bias',8.)),
                                          screen_radius_pruning=options.get('screen_radius_pruning',True))
        train = self.config['Training']
        apply_fourier_profile(options, self.config)
        train.update(monocular=False, pose_window=self.pose_window)
        train['init_itr_num'] = int(options.get('init_iterations', 1050))
        train['mapping_itr_num'] = int(options.get('iterations', 50))
        for name in ('gaussian_update_every','gaussian_update_offset','init_gaussian_update','mask_loss','flow_loss','geometry_depth','online_dssim_weight'):
            if name in options:
                train[name] = options[name]
        if train['init_itr_num'] < 1 or train['mapping_itr_num'] < 1:
            raise ValueError('positive initialization and mapping budgets required')
        self.config['Results'].update(save_dir=str(self.output), save_results=False)
        for key in ('pcd_downsample','pcd_downsample_init'):
            self.config['Dataset'][key] = int(options.get(key,self.config['Dataset'][key]))
        self.flow = flow_estimator or FlowEstimator(options.get('raft_weights','pretrained/raft-things.pth'),
                        self.device, scale=float(options.get('flow_scale',1.)),
                        iterations=int(options.get('flow_iterations',20)))
        self.flow_cache = {}
        cache_bytes=int(options.get('flow_cache_mb',0))*1024**2
        self.flow_gpu_cache=TensorLRU(cache_bytes) if cache_bytes>0 else None
        image_bytes=int(options.get('image_cache_mb',32 if options.get('memory_efficient',False) else 0))*1024**2
        self.image_gpu_cache=TensorLRU(image_bytes) if image_bytes>0 else None
        self.work_stats=WorkStats(self.device) if options.get('profile_work',False) else None
        self.sparse_geometry=SparseGeometry(self) if options.get('plane_weight',0) or options.get('rigidity_weight',0) else None
        self.deformation_prior = None
        self.contribution=ContributionFilter() if options.get('contribution_gate',False) else None
        root = Path(__file__).resolve().parents[3]
        paths = list((root/'src/flow_droid/mapping/reference').glob('*.py'))
        paths += [root/'src/flow_droid/mapping/reference/bonn.yaml']
        paths += [Path(__file__).parent/'photometric.py']
        paths += [Path(__file__).parent/'dynamic_view_allocation.py']
        paths += [Path(__file__).parent/'checkpoint.py']
        paths += [Path(__file__).parent/'efficiency.py',Path(__file__).parent/'temporal.py']
        paths += [Path(__file__).parent/'map_geometry.py']
        paths += [Path(__file__).parent/'nonrigid_evidence.py']
        paths += [Path(__file__).parent/'mask_source.py']
        paths += [Path(__file__).parent/'prebirth_pose.py']
        paths += [Path(__file__).parent/'causal_tracking.py',
                  root/'src/flow_droid/observability/refined.py']
        paths += [Path(__file__).parent/'delayed.py',Path(__file__).parent/'observations.py',
                  root/'src/flow_droid/observability/mapping.py']
        paths += list((root/'src/flow_droid/evaluation').glob('*.py'))
        paths += [root/'src/tracker.py',root/'src/motion_filter.py',root/'src/utils/datasets.py',
                  root/'src/trajectory_filler.py',root/'src/factor_graph.py',
                  root/'src/utils/mono_priors/metric_depth_estimators.py',
                  root/'src/flow_droid/tracking/depth_prior.py',root/'src/flow_droid/tracking/causal_pose.py',
                  root/'src/flow_droid/observability/trajectory.py']
        paths += [Path(__file__),root/'src/flow_droid/mapping/flow4d_mapper.py',root/'src/slam.py',
                  root/'src/flow_droid/mapping/u2d_runtime.py',root/'src/flow_droid/mapping/u2d_flow.py',
                  root/'src/flow_droid/mapping/u2d_geometry.py']
        self.source_hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in paths if p.is_file()}
        revision_file = root / 'SOURCE_REVISION'
        self.source_commit = (revision_file.read_text().strip() if revision_file.is_file() else
                              subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
        self.viewpoints = {}
        self.current_window = []
        self.iteration_count, self.last_sent = 0, 0
        self.occ_aware_visibility = {}
        self.monocular, self.initialized = False, True
        self.dynamic_model, self.sd, self.flow_ds = 'offset', True, 1
        self.flow_offset, self.insertion, self.depth_check, self.use_knn = True,True,True,True
        self.knn_n,self.knn_r,self.insertion_type = 16,.2,'new'
        self.dystart, self.save_results = 0, False
        self.refine_iterations = int(options.get('refine_iterations',1500))
        self.pipeline_params = SimpleNamespace(**self.config['pipeline_params'])
        self.opt_params = SimpleNamespace(**self.config['opt_params'])
        self.init_itr_num, self.mapping_itr_num = train['init_itr_num'],train['mapping_itr_num']
        self.window_size = int(train['window_size'])
        self.gaussian_update_every = train['gaussian_update_every']
        self.gaussian_update_offset = train['gaussian_update_offset']
        self.init_gaussian_update = train['init_gaussian_update']
        self.init_gaussian_reset = train['init_gaussian_reset']
        self.gaussian_th, self.init_gaussian_th = train['gaussian_th'],train['init_gaussian_th']
        self.gaussian_extent, self.init_gaussian_extent = 6.*train['gaussian_extent'],6.*train['init_gaussian_extent']
        self.gaussian_reset, self.size_threshold = train['gaussian_reset'],train['size_threshold']
        self.keyframe_optimizers, self.keyframe_scheduler = None, None
        with torch.cuda.device(self.device):
            self.background = torch.zeros(3,device=self.device)
            self.gaussians = GaussianModel(0,config=self.config,init_deform='offset',nframes=int(nframes))
            self.gaussians._delta_xyz = torch.nn.ParameterList()
            self.gaussians.init_lr(6.)
            self.gaussians.training_setup(self.opt_params)
            if options.get('sampling_seed') is not None:
                seed = int(options['sampling_seed'])
                self.gaussians.sampling_rng = np.random.default_rng(seed)

    def _camera(self, frame, viewpoint, rgb, depth, uncertainty, *, temporary=False):
        names = ('R','T','fx','fy','cx','cy','FoVx','FoVy','image_width','image_height',
                 'world_view_transform','full_proj_transform','projection_matrix','camera_center')
        values = {name:(getattr(viewpoint,name).detach().to(self.device).clone()
                        if torch.is_tensor(getattr(viewpoint,name)) else getattr(viewpoint,name))
                  for name in names}
        values.update(uid=int(frame),fid=int(frame),time=float(frame)/self.gaussians.nframes,
                      original_image=rgb.detach().cpu().clone(),
                      depth=depth.detach().cpu().numpy().copy(),backend=self)
        values['cam_rot_delta'] = (torch.nn.Parameter(torch.zeros(3,device=self.device),requires_grad=bool(self.pose_window))
                                   if temporary or self.pose_window or self.prebirth_pose_iterations else torch.zeros(3,device=self.device))
        values['cam_trans_delta'] = (torch.nn.Parameter(torch.zeros(3,device=self.device),requires_grad=bool(self.pose_window))
                                     if temporary or self.pose_window or self.prebirth_pose_iterations else torch.zeros(3,device=self.device))
        values['exposure_a'] = torch.nn.Parameter(torch.zeros(1,device=self.device))
        values['exposure_b'] = torch.nn.Parameter(torch.zeros(1,device=self.device))
        if temporary and self.options.get('mask_source') in ('yolo', 'none'):
            values['motion_mask'] = torch.ones(depth.shape, dtype=torch.bool, device=self.device)
        elif self.options.get('mask_source') in ('yolo', 'none'):
            values['motion_mask'] = torch.from_numpy(external_static_mask(
                self.options['mask_source'], frame, depth.shape,
                self.options.get('mask_cache'))).to(self.device)
        else:
            values['motion_mask'] = static_motion_mask(uncertainty.to(self.device), depth.shape,
                                                       float(self.options.get('u_threshold', .7)))
        u_only = self.options.get('mask_source') == 'u_only'
        if self.bidirectional_score or getattr(self, 'temporal_motion_support', False) or u_only:
            values['u_known_mask'] = known_uncertainty_mask(uncertainty.to(self.device), depth.shape)
        if u_only:
            values['uncertainty_only'] = True
        if self.nonrigid_evidence:
            values['evidence_available_frame'] = getattr(viewpoint, 'evidence_available_frame', frame)
        values['w2c'] = tcw(viewpoint,self.device).detach().clone()
        values['source_w2c'] = getattr(viewpoint, 'source_w2c', values['w2c']).detach().to(self.device).clone()
        if hasattr(viewpoint, 'causal_source_w2c'):
            values['causal_source_w2c'] = viewpoint.causal_source_w2c.detach().to(self.device).clone()
        intrinsic = torch.eye(3,device=self.device)
        intrinsic[0,0],intrinsic[1,1] = values['fx'],values['fy']
        intrinsic[0,2],intrinsic[1,2] = values['cx'],values['cy']
        values['intrinsic'] = intrinsic
        if not temporary:
            h,w = depth.shape
            yy,xx = torch.meshgrid(torch.arange(h,device=self.device)+.5,
                                  torch.arange(w,device=self.device)+.5,indexing='ij')
            self.def_pix = torch.stack((xx,yy,torch.ones_like(xx)),-1).reshape(-1,3)
            self.pix_ones = torch.ones(h*w,1,device=self.device)
        camera = FlowCamera(**values)
        if not temporary and hasattr(viewpoint, 'mapping_active_w2c'):
            active = viewpoint.mapping_active_w2c.to(self.device)
            camera.update_RT(active[:3, :3], active[:3, 3])
        if self.nonrigid_evidence and not temporary:
            initialize_camera_evidence(camera, camera.motion_mask, camera.evidence_available_frame)
            camera.temporal_motion = getattr(self, 'temporal_motion_support', False)
        return camera

    def refine_causal_pose(self, frame, viewpoint, rgb, depth, uncertainty):
        """Query a temporary camera; never register a node or step map/exposure Adam."""
        source = tcw(viewpoint, self.device).detach().clone()
        optimizer = getattr(self.gaussians, 'optimizer', None)
        if not isinstance(optimizer, torch.optim.Optimizer) or not optimizer.param_groups:
            return source.cpu(), dict(status='fallback', fallback='unsupported_map_optimizer',
                                      updates=0, render_calls=0, support_pixels=0)
        depth = depth.detach().to(self.device).float()
        depth = torch.where(torch.isfinite(depth) & (depth > .01), depth, 0.)
        camera = self._camera(frame, viewpoint, rgb, depth, uncertainty, temporary=True)
        static = ~self.gaussians.dygs
        result = refine_prebirth_pose(camera, self.gaussians,
            lambda view: render(view, self.gaussians, self.pipeline_params, self.background, mask=static),
            iterations=self.options.get('causal_pose_iterations', 0),
            rotation_lr=float(self.config['Training']['lr']['cam_rot_delta']),
            translation_lr=float(self.config['Training']['lr']['cam_trans_delta']),
            skip_reason='no_static_map' if not bool(static.any()) else None)
        result['pose_provenance'] = 'per_input_immutable_causal_source_static_map'
        result['exposure_optimized'] = False
        selected = source if result['fallback'] is not None else camera.w2c
        return selected.detach().cpu().clone(), result

    def _prebirth_pose(self, camera, first):
        """Run before registering the incoming node or creating its offsets."""
        static = ~self.gaussians.dygs
        skip_reason = 'first_node_anchor' if first else ('no_static_map' if not bool(static.any()) else None)
        weight = validate_relative_prior_weight(self.options.get('prebirth_pose_relative_prior_weight',0.))
        prediction, previous_frame = None, None
        if weight and self.options.get('prebirth_pose_iterations',0) and skip_reason is None:
            previous_frames = [frame for frame in self.viewpoints if frame < camera.uid]
            if not previous_frames:
                skip_reason = 'no_previous_node'
            else:
                previous_frame = max(previous_frames)
                previous = self.viewpoints[previous_frame]
                prediction = relative_pose_prediction(camera.source_w2c, previous.source_w2c, previous.w2c)
        result = refine_prebirth_pose(camera, self.gaussians,
            lambda view: render(view,self.gaussians,self.pipeline_params,self.background,mask=static),
            iterations=self.options.get('prebirth_pose_iterations',0),
            rotation_lr=float(self.config['Training']['lr']['cam_rot_delta']),
            translation_lr=float(self.config['Training']['lr']['cam_trans_delta']),
            skip_reason=skip_reason, relative_prior_weight=weight, relative_prediction=prediction)
        result.update(relative_prior_reference_frame=previous_frame,
                      frame_id=int(camera.uid), static_map_gaussians=int(static.sum()),
                      map_nodes_before=len(self.viewpoints),
                      dynamic_map_gaussians=int(self.gaussians.dygs.sum()))
        with (self.output/'prebirth_pose.jsonl').open('a') as handle:
            handle.write(json.dumps(result,allow_nan=False)+'\n')
        return result

    def refine_geometric_cameras(self, cameras, *, scope='online_node', fixed_uids=(), anchor_uid=None):
        """Pose-only static geometry; also callable on offline input cameras.

        Active old cameras are updated directly against the fixed map. Calling
        revise_pose here would move birth-anchor geometry and defeat that fit.
        """
        from .geometric_pose_window import (SETTINGS, observation_from_camera,
                                            static_map_points, optimize_geometric_window)
        started = time.perf_counter()
        cameras = list(cameras)
        points = static_map_points(self.gaussians, max_points=SETTINGS['max_map_points'])
        extracted_map = time.perf_counter()
        observations = [observation_from_camera(view, max_points=SETTINGS['max_observation_points'])
                        for view in cameras]
        extracted_observations = time.perf_counter()
        poses, report = optimize_geometric_window(observations, points,
            anchor_uid=anchor_uid, fixed_uids=fixed_uids)
        optimized = time.perf_counter()
        if report['status'] == 'optimized':
            for view in cameras:
                if not report['per_camera'][str(view.uid)]['fixed']:
                    pose = poses[view.uid].to(device=view.R.device, dtype=view.R.dtype)
                    view.update_RT(pose[:3,:3].clone(), pose[:3,3].clone())
        report.update(scope=scope, window_frame_ids=[int(view.uid) for view in cameras],
            map_extract_seconds=extracted_map-started,
            observation_extract_seconds=extracted_observations-extracted_map,
            camera_commit_seconds=time.perf_counter()-optimized,
            total_seconds=time.perf_counter()-started,
            map_reference='existing detached static Gaussian centers, no future nodes online',
            position_state='active mapper cameras; source/DROID unchanged')
        return report

    def _geometric_pose_window(self, camera, first):
        previous = [self.viewpoints[key] for key in sorted(self.viewpoints) if key < camera.uid]
        selected = previous[-(self.geometric_pose_window-1):]+[camera]
        anchor = min([camera.uid, *self.viewpoints])
        report = self.refine_geometric_cameras(selected, anchor_uid=anchor)
        if first:
            report['fallback'] = 'first_node_anchor'
        report.update(frame_id=int(camera.uid), map_nodes_before=len(self.viewpoints))
        with (self.output/'geometric_pose_window.jsonl').open('a') as handle:
            handle.write(json.dumps(report, allow_nan=False)+'\n')
        return report

    @torch.no_grad()
    def _new_node(self, camera):
        frame = camera.uid
        previous = max(self.viewpoints) if self.viewpoints else None
        count = int(self.gaussians.dygs.sum())
        self.gaussians.kf_list.append(frame)
        if previous is None:
            offset = torch.nn.Parameter(torch.zeros(0,3,device=self.device))
            self.gaussians._delta_xyz.append(offset)
            self.gaussians.optimizer.add_param_group({'params':offset,
                             'lr':self.opt_params.position_lr_init*self.gaussians.spatial_lr_scale,
                             'name':'delta_xyz_0'})
        elif count:
            old = self.viewpoints[previous]
            forward,_ = camera.generate_flow(camera.original_image.to(self.device),old.original_image.to(self.device))
            self.apply_flow_offset(forward,camera,old)
        else:
            self.gaussians.update_delta_xyz(frame,previous)
        return previous

    def _insert(self, camera, first):
        self._last_birth_geometry = dict(static_candidates=0,oriented=0,fallback_static=0,dynamic_unchanged=0)
        depth = camera.depth.copy()
        new_mask = None
        if not first and len(self.gaussians.get_xyz):
            with torch.no_grad():
                # Original backend.run checks the previous offset's dynamic
                # alpha before add_next_kf; insertion_mask uses current offset.
                dynamic = render(camera,self.gaussians,self.pipeline_params,self.background,
                                 dx=self.gaussians._delta_xyz[-2],ds=0,dr=0,mask=self.gaussians.dygs,render_mask=True)
                depth[(dynamic['render'][0]>.5).cpu().numpy()] = 0
                previous = self.viewpoints[self.find_closest_keyframe(camera.uid)]
                _,backward = camera.generate_flow(camera.original_image.to(self.device),previous.original_image.to(self.device))
                if self.nonrigid_evidence:
                    self._refresh_nonrigid_evidence(camera, previous, camera.evidence_available_frame, 'birth')
                new_mask = self.insertion_mask(camera,backward,previous)
                dynamic_mask = motion_dynamic(camera).cpu().numpy()
                depth = self.fill_depth_holes_with_motion_nn_np(depth,new_mask.cpu().numpy(), dynamic_mask)
                depth[dynamic_mask & (~new_mask).cpu().numpy()] = 0
                if self.options.get('selective_birth',False) and getattr(self,'_insertion_package',None) is not None:
                    package=self._insertion_package
                    redundant=redundant_pixels(torch.from_numpy(depth).to(self.device),package['depth'][0],
                                               package['opacity'][0],camera.original_image.to(self.device),package['render'])
                    depth[redundant.cpu().numpy()]=0
                    if self.work_stats:self.work_stats.counts['suppressed_birth_pixels']+=int(redundant.sum())
                    self._insertion_package=None
        if getattr(camera, 'temporal_motion', False) or getattr(camera, 'uncertainty_only', False):
            depth[~motion_known(camera).cpu().numpy()] = 0
        if not np.any(np.isfinite(depth)&(depth>.01)):
            return 0
        # Original global point sampling, nearest-neighbor scales, SH, alpha=.5.
        birth_camera = copy.copy(camera)
        birth_camera.original_image = camera.original_image.to(self.device)
        values = self.gaussians.create_pcd_from_image(birth_camera,init=first,depthmap=depth,new_mask=new_mask)
        xyz = values[0]
        if not len(xyz):
            return 0
        uv,z = project(xyz,camera)
        if self.options.get('birth_pixel_scale',False):
            values=list(values)
            downsample=self.config['Dataset']['pcd_downsample_init' if first else 'pcd_downsample']
            values[2]=pixel_scales(z,(camera.fx+camera.fy)/2,downsample)
        uv = uv.round().long()
        inside = ((z>0)&(uv[:,0]>=0)&(uv[:,0]<camera.image_width)&(uv[:,1]>=0)&(uv[:,1]<camera.image_height))
        dynamic = torch.zeros(len(xyz),dtype=torch.bool,device=self.device)
        dynamic[inside] = motion_dynamic(camera)[uv[inside,1],uv[inside,0]] if first else values[5][inside]
        if self.surface_birth:
            values = list(values)
            values[2],values[3],applied = surface_birth_parameters(
                xyz,values[2],values[3],dynamic,camera,thickness_ratio=self.surface_thickness_ratio)
            static_count,oriented = int((~dynamic).sum()),int(applied.sum())
            self._last_birth_geometry = dict(static_candidates=static_count,oriented=oriented,
                                             fallback_static=static_count-oriented,
                                             dynamic_unchanged=int(dynamic.sum()))
            if self.work_stats:
                self.work_stats.counts['surface_birth_points'] += oriented
        self.gaussians.extend_from_pcd(*values[:5],camera.uid,False,dynamic)
        return len(xyz)

    def _refresh_nonrigid_evidence(self, camera, previous, available_frame, reason):
        # Read only the flow already computed by the original mapping path.
        pair = self.flow_cache.get((camera.uid, previous.uid))
        started = time.perf_counter()
        before = self.work_stats.counts.get('flow_network_calls', 0) if self.work_stats else 0
        counts = refresh_camera_evidence(camera, previous, pair, available_frame,
                                         bidirectional_score=getattr(self, 'bidirectional_score', False),
                                         temporal_motion=getattr(self, 'temporal_motion_support', False))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        after = self.work_stats.counts.get('flow_network_calls', 0) if self.work_stats else 0
        if after != before:
            raise RuntimeError('evidence evaluation must not invoke RAFT')
        transfer_bytes = sum(x.numel() * x.element_size() for x in pair) if pair is not None else 0
        if self.work_stats:
            self.work_stats.counts['evidence_flow_upload_bytes'] += transfer_bytes
        event = {'frame_id': int(camera.uid), 'anchor_id': int(previous.uid),
                 'available_frame_id': int(available_frame) if available_frame is not None else None,
                 'reason': reason, 'flow_cached': pair is not None, 'extra_flow_calls': after - before,
                 'flow_upload_bytes': transfer_bytes, 'seconds': time.perf_counter() - started, **counts}
        with (self.output / 'evidence_events.jsonl').open('a') as handle:
            handle.write(json.dumps(event) + '\n')

    def update_evidence_uncertainty(self, frame, uncertainty, available_frame=None):
        camera = self.viewpoints[frame]
        if (getattr(camera, 'temporal_motion', False) and available_frame is not None
                and camera.u_available_frame is not None and int(available_frame) < camera.u_available_frame):
            raise ValueError('older uncertainty version')
        if self.bidirectional_score or getattr(self, 'temporal_motion_support', False):
            camera.u_known_mask = known_uncertainty_mask(uncertainty, camera.depth.shape)
        u = static_motion_mask(uncertainty, camera.depth.shape,
                               float(self.options.get('u_threshold', .7)))
        update_camera_uncertainty(camera, u, available_frame)

    def refresh_revised_evidence(self, available_frame):
        # The new temporal history is a snapshot at birth. Replaying revised
        # old observations would mix future pose information into that history.
        if getattr(self, 'bidirectional_score', False):
            return
        # All KF and delayed-observation poses have already been revised.
        for camera in sorted(self.viewpoints.values(), key=lambda c: c.uid):
            anchor = camera.evidence_anchor
            if anchor is None:
                continue
            previous = self.viewpoints.get(anchor)
            if previous is None:
                clear_camera_evidence(camera, available_frame)
                event = {'frame_id': int(camera.uid), 'anchor_id': int(anchor),
                         'available_frame_id': int(available_frame) if available_frame is not None else None,
                         'reason': 'missing_anchor', 'flow_cached': False, 'extra_flow_calls': 0,
                         'flow_upload_bytes': 0, 'seconds': 0.,
                         'unknown': camera.nonrigid_evidence.numel(), 'reliable_rigid': 0,
                         'nonrigid': 0, 'promoted': 0}
                with (self.output / 'evidence_events.jsonl').open('a') as handle:
                    handle.write(json.dumps(event) + '\n')
                continue
            current_pose, anchor_pose = tcw(camera, self.device), tcw(previous, self.device)
            pair_present = (camera.uid, previous.uid) in self.flow_cache
            if (pair_present != camera.evidence_flow_available
                    or (getattr(self, 'temporal_motion_support', False) and
                        camera.evidence_anchor_version != previous.evidence_version)
                    or camera.evidence_current_pose is None or camera.evidence_anchor_pose is None
                    or not torch.equal(current_pose, camera.evidence_current_pose)
                    or not torch.equal(anchor_pose, camera.evidence_anchor_pose)):
                self._refresh_nonrigid_evidence(camera, previous, available_frame, 'revision')

    def _window(self, camera):
        ids = sorted(self.viewpoints,reverse=True)
        recent = ids[:3]
        depth = torch.from_numpy(camera.depth).to(self.device)
        pixels = torch.nonzero(depth>.01)[::max(1,depth.numel()//1600)][:1600]
        if not len(pixels):
            return recent
        points = unproject(pixels[:,[1,0]].float(),depth[pixels[:,0],pixels[:,1]],camera)
        candidates = []
        for frame in ids[3:]:
            uv,z = project(points,self.viewpoints[frame])
            if bool(((z>0)&(uv[:,0]>0)&(uv[:,0]<camera.image_width)&(uv[:,1]>0)&(uv[:,1]<camera.image_height)).any()):
                candidates.append(frame)
        order = torch.randperm(len(candidates)).tolist()
        return recent+[candidates[i] for i in order[:self.window_size-len(recent)]]

    def step(self, frame, viewpoint, rgb, measured_depth, uncertainty):
        if getattr(self,'_checkpoint_loaded',False):
            raise RuntimeError('loaded maps support evaluation/refinement only, not online SLAM resume')
        started = time.perf_counter()
        with torch.cuda.device(self.device):
            depth = measured_depth.detach().to(self.device).float()
            depth = torch.where(torch.isfinite(depth)&(depth>.01),depth,0.)
            camera = self._camera(frame,viewpoint,rgb,depth,uncertainty)
            first = not self.viewpoints
            with self.work_stats.phase('prebirth_pose') if self.work_stats else nullcontext():
                prebirth = self._prebirth_pose(camera,first)
            geometry = None
            if getattr(self, 'geometric_pose_window', 0):
                with self.work_stats.phase('geometric_pose_window') if self.work_stats else nullcontext():
                    geometry = self._geometric_pose_window(camera,first)
            with self.work_stats.phase('motion_initialization') if self.work_stats else nullcontext():
                self._new_node(camera)
            self.viewpoints[frame] = camera
            with self.work_stats.phase('insertion') if self.work_stats else nullcontext():
                born = self._insert(camera,first)
            if not len(self.gaussians.get_xyz):
                raise RuntimeError(f'frame {frame}: no valid measured depth for Flow4D initialization')
            self.current_window = self._window(camera)
            if self.persistent_exposure:
                self.exposure_state.add(frame,camera)
                self.keyframe_optimizers = self.exposure_state.optimizer
                if self.pose_window:
                    pose_views = [self.viewpoints[key] for key in self.current_window[:self.pose_window]]
                    pose_views = [view for view in pose_views if view.uid != min(self.viewpoints)]
                    existing = {id(parameter) for group in self.keyframe_optimizers.param_groups
                                for parameter in group['params']}
                    pose_rot = [view.cam_rot_delta for view in pose_views if id(view.cam_rot_delta) not in existing]
                    pose_trans = [view.cam_trans_delta for view in pose_views if id(view.cam_trans_delta) not in existing]
                    if pose_rot:
                        self.keyframe_optimizers.add_param_group(
                            {'params':pose_rot, 'lr':float(self.config['Training']['lr']['cam_rot_delta'])})
                    if pose_trans:
                        self.keyframe_optimizers.add_param_group(
                            {'params':pose_trans, 'lr':float(self.config['Training']['lr']['cam_trans_delta'])})
                if self.keyframe_scheduler is None:
                    self.keyframe_scheduler = torch.optim.lr_scheduler.ConstantLR(self.keyframe_optimizers,factor=1.)
            else:
                exposures = [p for key in self.current_window if key!=min(self.viewpoints)
                             for p in (self.viewpoints[key].exposure_a,self.viewpoints[key].exposure_b)]
                pose_views = [self.viewpoints[key] for key in self.current_window[:self.pose_window]]
                pose_views = [view for view in pose_views if view.uid != min(self.viewpoints)]
                pose_rot = [view.cam_rot_delta for view in pose_views]
                pose_trans = [view.cam_trans_delta for view in pose_views]
                groups = [{'params':exposures,'lr':.01}]
                if pose_rot:
                    groups.append({'params':pose_rot,'lr':float(self.config['Training']['lr']['cam_rot_delta'])})
                if pose_trans:
                    groups.append({'params':pose_trans,'lr':float(self.config['Training']['lr']['cam_trans_delta'])})
                self.keyframe_optimizers = torch.optim.Adam(groups)
                self.keyframe_scheduler = torch.optim.lr_scheduler.ConstantLR(self.keyframe_optimizers,factor=1.)
            with self.work_stats.phase('optimization') if self.work_stats else nullcontext():
                if first:
                    self.dystart = frame
                    self.initialize_map(frame,camera)
                    steps = self.init_itr_num
                else:
                    self.map(self.current_window,iters=self.mapping_itr_num,dynamic_network='offset')
                    steps = getattr(self,'completed_mapping_iterations',self.mapping_itr_num)
            result = dict(frame_id=int(frame),iterations=steps,born=born,
                          static_count=int((~self.gaussians.dygs).sum()),dynamic_count=int(self.gaussians.dygs.sum()),
                          window_frames=self.current_window,depth_source='measured_rgbd',
                          prebirth_pose=prebirth,
                          pruning_events=getattr(self.gaussians,'pruning_events',[]),
                          seconds=time.perf_counter()-started,
                          last_objective=getattr(self,'last_loss',None))
            self.gaussians.pruning_events = []
            if self.surface_birth:
                result['birth_geometry'] = self._last_birth_geometry
            if geometry is not None:
                result['geometric_pose_window'] = geometry
            if self.work_stats:
                result['work']=self.work_stats.finish()
                result['memory']=self.memory_report()
                result['seconds']=time.perf_counter()-started
            with (self.output/'mapping.jsonl').open('a') as handle:
                handle.write(json.dumps(result,allow_nan=False)+'\n')
            return result

    def memory_report(self):
        gs=self.gaussians
        size=lambda tensors:sum(t.numel()*t.element_size() for t in tensors if torch.is_tensor(t))
        result = dict(offset_bytes=size(gs._delta_xyz),
                    gaussian_parameter_bytes=size(p for g in gs.optimizer.param_groups for p in g['params']),
                    gaussian_adam_bytes=size(v for s in gs.optimizer.state.values() for v in s.values()),
                    cpu_rgb_bytes=size(c.original_image for c in self.viewpoints.values()),
                    gpu_motion_mask_bytes=size(c.motion_mask for c in self.viewpoints.values()),
                    cpu_flow_bytes=size(t for pair in self.flow_cache.values() for t in pair),
                    gpu_flow_cache_bytes=self.flow_gpu_cache.bytes if self.flow_gpu_cache else 0,
                    gpu_image_cache_bytes=self.image_gpu_cache.bytes if self.image_gpu_cache else 0,
                    geometry_cache_bytes=self.sparse_geometry.cache.bytes if self.sparse_geometry is not None else 0,
                    temporal_parameter_bytes=size(p for g in gs.optimizer.param_groups
                                                  if g['name'].startswith(('fourier_','gmm_','rot_')) or g['name']=='tstart' for p in g['params']),
                    peak_torch_cuda_bytes=torch.cuda.max_memory_allocated(self.device))
        if self.nonrigid_evidence:
            result['gpu_evidence_mask_bytes'] = size(t for c in self.viewpoints.values()
                for t in (c.u_static_mask, c.nonrigid_evidence))
        return result

    def record_optimization(self, iteration, window, history):
        if not self.work_stats:return
        with (self.output/'optimization.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(node=max(self.viewpoints),iteration=iteration,window=window,history=history))+'\n')

    @torch.no_grad()
    def observe_contribution(self, camera, package, offset, iteration):
        if self.contribution is None or iteration%10:return
        gs=self.gaussians
        points=gs.get_xyz.clone();points[gs.dygs]+=offset.detach()
        uv,z=project(points,camera)
        observed=sample(camera.original_image.to(self.device),uv)
        prediction=sample(camera.exposure_a.exp()*package['render']+camera.exposure_b,uv)
        measured=sample(torch.from_numpy(camera.depth).to(self.device),uv)[:,0]
        valid=(package['visibility_filter']&(package['n_touched']>0)
               &(gs.unique_kfIDs.to(self.device)<=camera.uid)&(z>0)&(measured>.01)&((z-measured).abs()<.05+.02*measured)
               &(uv[:,0]>=0)&(uv[:,0]<camera.image_width-1)&(uv[:,1]>=0)&(uv[:,1]<camera.image_height-1))
        errors=(observed-prediction).abs().mean(-1)
        errors[~valid]=float('nan')
        self.contribution.update((gs._xyz.data_ptr(),len(points)),camera.uid,errors)

    @torch.no_grad()
    def gate_densification(self):
        if self.contribution is None or not self.contribution.views:return
        gs=self.gaussians
        if self.contribution.key!=(gs._xyz.data_ptr(),len(gs.get_xyz)):return
        keep=self.contribution.keep()
        gs.xyz_gradient_accum[~keep]=0
        if self.work_stats:self.work_stats.counts['densification_filtered_points']+=int((~keep).sum())

    def sparse_flow_active(self, iteration):
        return bool(self.options.get('sparse_flow',False)) and iteration%int(self.options.get('dense_flow_every',4))!=0

    def geometry_loss(self, camera, offset):
        loss = self.sparse_geometry.loss(camera,offset) if self.sparse_geometry is not None else self.gaussians._xyz.sum()*0.
        if getattr(self, 'deformation_prior', None) is not None:
            loss = loss + self.deformation_prior.loss(self.gaussians, camera.uid, offset)
        return loss

    def sparse_flow_loss(self, camera):
        gs=self.gaussians
        previous=self.find_closest_keyframe(camera.uid)
        zero=gs._xyz.sum()*0.
        if previous is None or not bool(gs.dygs.any()):
            return zero
        other=self.viewpoints[previous]
        current_index=gs.kf_list.index(camera.uid);previous_index=gs.kf_list.index(previous)
        indices=torch.nonzero(gs.get_delta_mask(previous_index),as_tuple=False)[:,0]
        cap=int(self.options.get('sparse_flow_points',2048))
        indices=indices[::max(1,(len(indices)+cap-1)//cap)][:cap]
        if not len(indices):
            return zero
        base=gs.get_xyz[gs.dygs].detach()[indices]
        current=base+gs.get_delta_xyz(current_index)[indices]
        past=base+gs.get_delta_xyz(previous_index)[indices]
        forward,backward=camera.generate_flow(camera.original_image,other.original_image)
        scale=forward.new_tensor([camera.image_width/2,camera.image_height/2])[:,None,None]
        forward=forward.permute(2,0,1)*scale;backward=backward.permute(2,0,1)*scale
        depths=[torch.from_numpy(c.depth).to(self.device) for c in (other,camera)]
        terms=[];support=0
        for x,y,a,b,da,db,f,r in ((past,current,other,camera,*depths,forward,backward),
                                (current,past,camera,other,depths[1],depths[0],backward,forward)):
            dynamic_mask = motion_dynamic(a)
            loss,count=sparse_projection_loss(x,y,a,b,da,db,f,r,dynamic_mask)
            # Preserve source dense loss's full-image mask-area scaling.
            terms.append(loss*dynamic_mask.float().mean())
            support+=count
        if self.work_stats:
            self.work_stats.counts['sparse_flow_pairs']+=1
            self.work_stats.counts['sparse_flow_valid_centers']+=support
        return sum(terms)

    def color_refinement(self, dynamic_network=False):
        if getattr(self,'_checkpoint_loaded',False) and not self._checkpoint_trainable:
            raise RuntimeError('evaluation-only checkpoint cannot be optimized')
        if self.refine_iterations<=0:
            return
        self._refinement_tick = time.perf_counter()
        with torch.cuda.device(self.device):
            if self.work_stats:
                self.work_stats.counts.clear()
            opacity_only = self.options.get('refine_opacity_only', False)
            phase = self.gaussians.opacity_only_refinement() if opacity_only else nullcontext()
            with phase, self.work_stats.phase('refinement') if self.work_stats else nullcontext():
                try:
                    weight = float(self.options.get('refine_opacity_ray_weight', 0.))
                    if opacity_only and weight:
                        from .opacity_ray_runtime import load_pairs, prepare_current_map, sample_auxiliary, PairCycleSampler
                        threshold = float(self.options.get('refine_opacity_ray_min_weight', .01))
                        path = self.options.get('refine_opacity_ray_evidence_path')
                        if path:
                            self._ray_pairs, metadata = load_pairs(self, path, threshold)
                        else:
                            self._ray_pairs, metadata = prepare_current_map(self, threshold)
                        self._ray_sampler = PairCycleSampler(len(self._ray_pairs), seed=int(self.options.get('refine_seed',43)))
                        probe = sample_auxiliary(self, self._ray_pairs[0])
                        names = ('_gmm_logits','_gmm_opacity_means','_gmm_opacity_scales','_gmm_amp')
                        grads = torch.autograd.grad(probe, [getattr(self.gaussians,n) for n in names], allow_unused=True)
                        calibration = {'raw_auxiliary':float(probe.detach()),
                                       'weighted_auxiliary':weight*float(probe.detach()),
                                       'opacity_gradient_norms':{n:(float(g.norm()) if g is not None else 0.) for n,g in zip(names,grads)},
                                       'uid':self._ray_pairs[0]['uid'],'row':self._ray_pairs[0]['row'],
                                       'sample_count':len(self._ray_pairs),'sampling':'shuffled complete cycles, uniform marginal over confirmed (uid,row) pairs',
                                       'normalization':'mean over row-specific confirmed reliable pixels',
                                       'threshold':threshold,'coverage':metadata}
                        (self.output/'opacity_ray_calibration.json').write_text(json.dumps(calibration,indent=2,allow_nan=False)+'\n')
                    super().color_refinement(dynamic_network=dynamic_network)
                finally:
                    self.__dict__.pop('_ray_pairs', None)
                    self.__dict__.pop('_ray_sampler', None)
            if self.work_stats:
                (self.output/'refinement_work.json').write_text(json.dumps(
                    dict(work=self.work_stats.finish(),memory=self.memory_report()),indent=2))
        self.refinement_completed = True

    def record_refinement(self, iteration, objective, frames):
        loss = float(objective.detach())
        now = time.perf_counter()
        record = {'iteration':iteration,'frame_ids':frames,'objective':loss,
                  'gaussians':len(self.gaussians.get_xyz),
                  'seconds':now-self._refinement_tick}
        self._refinement_tick = now
        with (self.output/'refinement.jsonl').open('a') as handle:
            handle.write(json.dumps(record,allow_nan=False)+'\n')

    @torch.no_grad()
    def revise_pose(self, frame, new_tcw):
        """Apply DROID pose revisions one-way, once per observed time node."""
        if frame not in self.viewpoints:
            return
        camera = self.viewpoints[frame]
        old_tcw = tcw(camera,self.device)
        new_tcw = new_tcw.detach().to(self.device)
        if torch.allclose(old_tcw,new_tcw,atol=1e-7,rtol=0):
            return
        from scipy.spatial.transform import Rotation
        from .reference.renderer import quaternion_multiply
        delta = torch.linalg.inv(new_tcw) @ old_tcw
        r,t = delta[:3,:3],delta[:3,3]
        gs = self.gaussians
        index = gs.kf_list.index(frame)
        xyz = gs.get_mapped_means3D(frame)[gs.dygs]
        uv,z = project(xyz,camera)
        observed = sample(torch.from_numpy(camera.depth).to(self.device),uv)[:,0]
        supported = ((z>0)&(observed>.01)&((z-observed).abs()<.3)&
                     (uv[:,0]>=0)&(uv[:,0]<camera.image_width)&(uv[:,1]>=0)&(uv[:,1]<camera.image_height))
        anchor = (gs.unique_kfIDs==frame).to(self.device)
        dynamic_anchor = anchor[gs.dygs]
        old = gs._xyz[anchor].clone()
        gs._xyz[anchor] = old @ r.T+t
        shift = old-gs._xyz[anchor]
        for offset in gs._delta_xyz:
            offset[dynamic_anchor] += shift[gs.dygs[anchor]]
        xyzw = Rotation.from_matrix(r.cpu().numpy()).as_quat()
        q = torch.tensor(xyzw[[3,0,1,2]],device=self.device,dtype=gs._rotation.dtype)
        gs._rotation[anchor] = quaternion_multiply(q.expand_as(gs._rotation[anchor]),gs._rotation[anchor])
        if gs.use_gmm_rot:
            gs._rot_quat[dynamic_anchor] = quaternion_multiply(q.expand_as(gs._rot_quat[dynamic_anchor]),gs._rot_quat[dynamic_anchor])
        current = gs._delta_xyz[index]
        base = gs._xyz[gs.dygs]
        physical = base[supported]+current[supported]
        current[supported] = physical @ r.T+t-base[supported]
        rotation_state=[(gs._rot_quat,dynamic_anchor)] if gs.use_gmm_rot else []
        for parameter,mask in [(gs._xyz,anchor),(gs._rotation,anchor),(current,supported)]+rotation_state:
            for key in ('exp_avg','exp_avg_sq'):
                value = gs.optimizer.state.get(parameter,{}).get(key)
                if value is not None:
                    value[mask] = 0
        camera.R, camera.T = new_tcw[:3,:3].clone(),new_tcw[:3,3].clone()
        camera.geometry_version=getattr(camera,'geometry_version',0)+1
        camera.world_view_transform = new_tcw.T.contiguous()
        camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
        camera.camera_center = torch.linalg.inv(new_tcw)[:3,3]
        camera.w2c = new_tcw.clone()

    @torch.no_grad()
    def revise_source_pose(self, frame, new_source_tcw):
        """Apply a new tracker pose while preserving the active map correction."""
        if frame not in self.viewpoints:
            return
        camera = self.viewpoints[frame]
        new_source_tcw = new_source_tcw.detach().to(self.device)
        old_source_tcw = getattr(camera, 'source_w2c', tcw(camera, self.device)).detach()
        if torch.allclose(old_source_tcw, new_source_tcw, atol=1e-7, rtol=0):
            return
        old_active_tcw = tcw(camera, self.device)
        correction = old_active_tcw @ torch.linalg.inv(old_source_tcw)
        self.revise_pose(frame, correction @ new_source_tcw)
        camera.source_w2c = new_source_tcw.clone()

    def render(self, frame, mode='joint'):
        if mode not in ('static','dynamic','joint'):
            raise ValueError('render mode must be static/dynamic/joint')
        camera = self.viewpoints[frame]
        mask = None if mode=='joint' else (self.gaussians.dygs if mode=='dynamic' else ~self.gaussians.dygs)
        offset = self.gaussians._delta_xyz[self.gaussians.kf_list.index(frame)]
        return render(camera,self.gaussians,self.pipeline_params,self.background,
                      dx=offset,ds=0,dr=0,mask=mask)

    def save(self, name='flow4d_map.pt'):
        if getattr(self,'_checkpoint_loaded',False) and not self._checkpoint_trainable:
            raise RuntimeError('evaluation-only maps cannot save training checkpoints')
        names = ('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity',
                 'dygs','unique_kfIDs','n_obs','_gmm_logits','_gmm_means','_gmm_scales',
                 '_gmm_opacity_means','_gmm_opacity_scales',
                 '_gmm_amp','_tstart','_rot_logits','_rot_quat')
        payload = {'schema':('flow4d-reference.opacity.v1' if hasattr(self.gaussians, '_gmm_opacity_means') else 'flow4d-reference.v1'),'source':'Flow4DGS-SLAM@ecb4e94',
                   'source_commit':self.source_commit,'source_hashes':self.source_hashes,
                   'raft_sha256':getattr(self.flow,'weight_sha256',None),
                   'config':self.config,'options':self.options,'nframes':self.gaussians.nframes,
                   'background':self.background.detach().cpu(),
                   'state':{name:getattr(self.gaussians,name).detach().cpu() for name in names if hasattr(self.gaussians,name)},
                   'temporal_state':{f'fourier_{k}':v.detach().cpu() for k,v in self.gaussians.fourier.fields.items()}
                                     if self.gaussians.fourier is not None else None,
                   'offsets':[p.detach().cpu() for p in self.gaussians._delta_xyz],
                   'kf_list':self.gaussians.kf_list,'global_iteration':self.iteration_count,
                   'refinement_completed':self.refinement_completed,
                   'parent_checkpoint':getattr(self,'parent_checkpoint',None),
                   'exposure_optimizer':self.keyframe_optimizers.state_dict() if self.keyframe_optimizers is not None else None,
                   'exposure_frames':list(self.exposure_state.frames) if self.exposure_state is not None else None,
                   'sampling_rng_state':getattr(self.gaussians,'sampling_rng',None).bit_generator.state
                                         if hasattr(self.gaussians,'sampling_rng') else None,
                   'cameras':{key:{name:value.detach().cpu() if torch.is_tensor(value) else value
                                   for name,value in vars(view).items() if name!='backend'}
                              for key,view in self.viewpoints.items()},
                   'optimizer':self.gaussians.optimizer.state_dict()}
        temp = self.output/(name+'.tmp')
        torch.save(payload,temp)
        temp.replace(self.output/name)

    @torch.no_grad()
    def evaluate(self, tag, *, ground_truth=None):
        """Original Flow4D masked RGB/raw-depth metrics plus explicit diagnostics."""
        from PIL import Image
        from .reference.loss_utils import ssim
        from ..evaluation.run_report import mapping_trajectory
        folder = self.output/tag
        folder.mkdir(exist_ok=True)
        records = []
        with torch.cuda.device(self.device):
            for frame,camera in sorted(self.viewpoints.items()):
                rgb = camera.original_image.to(self.device)
                depth = torch.from_numpy(camera.depth).to(self.device)
                valid = depth>0
                package = self.render(frame)
                image = package['render'].clamp(0,1)
                mask = (rgb>0)&valid[None]
                expected = package['depth'][0]/package['opacity'][0].clamp_min(1e-6)
                mse = (image[mask]-rgb[mask]).square().mean()
                corrected = (camera.exposure_a.exp()*package['render']+camera.exposure_b).clamp(0,1)
                observed = observed_image(package['render'],camera,refined=self.refinement_completed,
                                          refine_exposure=self.refine_exposure).clamp(0,1)
                record = dict(frame_id=frame,psnr=float(-10*mse.clamp_min(1e-12).log10()) if bool(mask.any()) else None,
                              ssim=float(ssim(image,rgb)),
                              psnr_exposure_corrected=float(-10*(corrected-rgb).square().mean().clamp_min(1e-12).log10()),
                              depth_l1_raw=float((package['depth'][0][valid]-depth[valid]).abs().mean()) if bool(valid.any()) else None,
                              depth_l1_expected=float((expected[valid]-depth[valid]).abs().mean()) if bool(valid.any()) else None,
                              valid_depth_pixels=int(valid.sum()),
                              dynamic_candidate_fraction=float(motion_dynamic(camera).float().mean()))
                if getattr(camera, 'temporal_motion', False):
                    record['motion_unknown_fraction'] = float((~motion_known(camera)).float().mean())
                error = (observed-rgb).square().sum(0)
                invalid = ~valid
                record.update(psnr_raw_full=masked_psnr(image,rgb),
                              psnr_observed_full=masked_psnr(observed,rgb),
                              psnr_observed_masked=masked_psnr(observed,rgb,mask),
                              ssim_observed=float(ssim(observed,rgb)),
                              psnr_static_candidate_observed=masked_psnr(observed,rgb,mask&motion_static(camera)[None]),
                              psnr_dynamic_candidate_observed=masked_psnr(observed,rgb,mask&motion_dynamic(camera)[None]),
                              psnr_invalid_depth_observed=masked_psnr(observed,rgb,invalid[None]),
                              invalid_depth_error_fraction=float(error[invalid].sum()/error.sum().clamp_min(1e-12)),
                              low_opacity_valid_fraction=float((package['opacity'][0][valid]<.9).float().mean()) if bool(valid.any()) else None)
                for label,candidate in (('static',motion_static(camera)),('dynamic',motion_dynamic(camera))):
                    support = valid&candidate
                    record[f'depth_l1_expected_{label}_candidate'] = (
                        float((expected[support]-depth[support]).abs().mean()) if bool(support.any()) else None)
                records.append(record)
                if self.options.get('save_images',True):
                    for mode in ('static','dynamic','joint'):
                        result = package if mode=='joint' else self.render(frame,mode)
                        pixels = (result['render'].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                        Image.fromarray(pixels).save(folder/f'{frame:06d}_{mode}.png')
                        np.savez_compressed(folder/f'{frame:06d}_{mode}_depth.npz',
                                            accumulated=result['depth'].cpu().numpy(),
                                            opacity=result['opacity'].cpu().numpy())
                    Image.fromarray((motion_dynamic(camera).cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_motion.png')
                    Image.fromarray((observed.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_observed.png')
                    Image.fromarray(((observed-rgb).abs().mean(0).cpu().numpy()*255).clip(0,255).astype(np.uint8)).save(folder/f'{frame:06d}_rgb_error.png')
        mean = {}
        for key in records[0]:
            if key=='frame_id':
                continue
            supported = [row[key] for row in records if row[key] is not None]
            mean[key] = sum(supported)/len(supported) if supported else None
        summary = {'protocol':'Flow4D masked RGB/raw-depth, retained training keyframes; expected depth separate',
                   'tag':tag,'frames':records,'mean':mean,
                   'observed_image_model':'raw refined RGB' if self.refinement_completed and not self.refine_exposure
                                          else 'exp(exposure_a)*canonical_RGB+exposure_b',
                   'candidate_mask_protocol':'DROID uncertainty candidates, not semantic ground truth',
                   'static_gaussians':int((~self.gaussians.dygs).sum()),
                   'dynamic_gaussians':int(self.gaussians.dygs.sum())}
        frames = [record['frame_id'] for record in records]
        poses = np.stack([torch.linalg.inv(self.viewpoints[frame].w2c).cpu().numpy() for frame in frames])
        np.savez_compressed(folder/'rendering_poses.npz',frame_ids=np.asarray(frames),c2w=poses)
        summary.update(mapping_trajectory(frames,poses,ground_truth))
        (folder/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        return summary
