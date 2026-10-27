"""DROID observations into the original shared Flow4D offset/GMM map.

The backend owns all static/dynamic Gaussian parameters and exposure. Poses
and frontend uncertainty are consumed one-way. See reference/SOURCE.md.
"""
import copy
import hashlib
import json
import time
import subprocess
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


def static_motion_mask(uncertainty, shape, threshold=.7):
    u = uncertainty.detach().float().squeeze()
    if tuple(u.shape) != tuple(shape):
        u = F.interpolate(u[None,None], shape, mode='bilinear', align_corners=False)[0,0]
    return torch.isfinite(u) & (u <= threshold)


class FlowCamera(SimpleNamespace):
    def generate_flow(self, image, image_last, ds=1, return_full=False):
        # Reference Camera.generate_flow returns last->current, current->last.
        if self.uid not in self.backend.flow_cache:
            self.backend.flow_cache[self.uid] = (
                self.backend.flow(image_last, image).cpu(),
                self.backend.flow(image, image_last).cpu())
        pair = self.backend.flow_cache[self.uid]
        result = []
        for value in pair:
            value = value.to(image.device)
            h,w = value.shape[-2:]
            value = value*value.new_tensor([2./w,2./h])[:,None,None]
            if ds != 1:
                value = F.interpolate(value[None], scale_factor=1/ds, mode='bilinear', align_corners=False)[0]
            result.append(value.permute(1,2,0))
        return tuple(result)


class Flow4DBackend(ReferenceMapping):
    def __init__(self, options, device, output, *, nframes, flow_estimator=None):
        self.options = dict(options)
        self.persistent_exposure = bool(options.get('persistent_exposure',False))
        self.refine_exposure = bool(options.get('refine_exposure',False))
        self.refinement_completed = False
        self.isotropic_weight = float(options.get('isotropic_weight',10.))
        if options.get('geometry_depth','accumulated') not in ('accumulated','expected'):
            raise ValueError('geometry_depth must be accumulated or expected')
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
        train = self.config['Training']
        train.update(monocular=False, pose_window=0)
        train['init_itr_num'] = int(options.get('init_iterations', 1050))
        train['mapping_itr_num'] = int(options.get('iterations', 50))
        for name in ('gaussian_update_every','gaussian_update_offset','init_gaussian_update','mask_loss','flow_loss','geometry_depth'):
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
        root = Path(__file__).resolve().parents[3]
        paths = list((root/'src/flow_droid/mapping/reference').glob('*.py'))
        paths += [root/'src/flow_droid/mapping/reference/bonn.yaml']
        paths += [Path(__file__).parent/'photometric.py']
        paths += [Path(__file__).parent/'checkpoint.py']
        paths += list((root/'src/flow_droid/evaluation').glob('*.py'))
        paths += [root/'src/tracker.py',root/'src/motion_filter.py',root/'src/utils/datasets.py',
                  root/'src/trajectory_filler.py',root/'src/factor_graph.py',
                  root/'src/flow_droid/tracking/depth_prior.py',root/'src/flow_droid/tracking/causal_pose.py',
                  root/'src/flow_droid/observability/trajectory.py']
        paths += [Path(__file__),root/'src/flow_droid/mapping/flow4d_mapper.py',root/'src/slam.py',
                  root/'src/flow_droid/mapping/u2d_runtime.py',root/'src/flow_droid/mapping/u2d_flow.py',
                  root/'src/flow_droid/mapping/u2d_geometry.py']
        self.source_hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in paths if p.is_file()}
        self.source_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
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

    def _camera(self, frame, viewpoint, rgb, depth, uncertainty):
        names = ('R','T','fx','fy','cx','cy','FoVx','FoVy','image_width','image_height',
                 'world_view_transform','full_proj_transform','projection_matrix','camera_center')
        values = {name:(getattr(viewpoint,name).detach().to(self.device).clone()
                        if torch.is_tensor(getattr(viewpoint,name)) else getattr(viewpoint,name))
                  for name in names}
        values.update(uid=int(frame),fid=int(frame),time=float(frame)/self.gaussians.nframes,
                      original_image=rgb.detach().cpu().clone(),
                      depth=depth.detach().cpu().numpy().copy(),backend=self)
        values['cam_rot_delta'] = torch.zeros(3,device=self.device)
        values['cam_trans_delta'] = torch.zeros(3,device=self.device)
        values['exposure_a'] = torch.nn.Parameter(torch.zeros(1,device=self.device))
        values['exposure_b'] = torch.nn.Parameter(torch.zeros(1,device=self.device))
        values['motion_mask'] = static_motion_mask(uncertainty.to(self.device),depth.shape,
                                                  float(self.options.get('u_threshold',.7)))
        values['w2c'] = tcw(viewpoint,self.device).detach().clone()
        intrinsic = torch.eye(3,device=self.device)
        intrinsic[0,0],intrinsic[1,1] = values['fx'],values['fy']
        intrinsic[0,2],intrinsic[1,2] = values['cx'],values['cy']
        values['intrinsic'] = intrinsic
        h,w = depth.shape
        yy,xx = torch.meshgrid(torch.arange(h,device=self.device)+.5,
                              torch.arange(w,device=self.device)+.5,indexing='ij')
        self.def_pix = torch.stack((xx,yy,torch.ones_like(xx)),-1).reshape(-1,3)
        self.pix_ones = torch.ones(h*w,1,device=self.device)
        return FlowCamera(**values)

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
                new_mask = self.insertion_mask(camera,backward,previous)
                depth = self.fill_depth_holes_with_motion_nn_np(depth,new_mask.cpu().numpy(),
                                                               (~camera.motion_mask).cpu().numpy())
                depth[(~camera.motion_mask).cpu().numpy() & (~new_mask).cpu().numpy()] = 0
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
        uv = uv.round().long()
        inside = ((z>0)&(uv[:,0]>=0)&(uv[:,0]<camera.image_width)&(uv[:,1]>=0)&(uv[:,1]<camera.image_height))
        dynamic = torch.zeros(len(xyz),dtype=torch.bool,device=self.device)
        dynamic[inside] = ~camera.motion_mask[uv[inside,1],uv[inside,0]] if first else values[5][inside]
        self.gaussians.extend_from_pcd(*values[:5],camera.uid,False,dynamic)
        return len(xyz)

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
            self._new_node(camera)
            self.viewpoints[frame] = camera
            born = self._insert(camera,first)
            if not len(self.gaussians.get_xyz):
                raise RuntimeError(f'frame {frame}: no valid measured depth for Flow4D initialization')
            self.current_window = self._window(camera)
            if self.persistent_exposure:
                self.exposure_state.add(frame,camera)
                self.keyframe_optimizers = self.exposure_state.optimizer
                if self.keyframe_scheduler is None:
                    self.keyframe_scheduler = torch.optim.lr_scheduler.ConstantLR(self.keyframe_optimizers,factor=1.)
            else:
                exposures = [p for key in self.current_window if key!=min(self.viewpoints)
                             for p in (self.viewpoints[key].exposure_a,self.viewpoints[key].exposure_b)]
                self.keyframe_optimizers = torch.optim.Adam([{'params':exposures,'lr':.01}])
                self.keyframe_scheduler = torch.optim.lr_scheduler.ConstantLR(self.keyframe_optimizers,factor=1.)
            if first:
                self.dystart = frame
                self.initialize_map(frame,camera)
                steps = self.init_itr_num
            else:
                self.map(self.current_window,iters=self.mapping_itr_num,dynamic_network='offset')
                steps = self.mapping_itr_num
            result = dict(frame_id=int(frame),iterations=steps,born=born,
                          static_count=int((~self.gaussians.dygs).sum()),dynamic_count=int(self.gaussians.dygs.sum()),
                          window_frames=self.current_window,depth_source='measured_rgbd',
                          seconds=time.perf_counter()-started,
                          last_objective=getattr(self,'last_loss',None))
            with (self.output/'mapping.jsonl').open('a') as handle:
                handle.write(json.dumps(result,allow_nan=False)+'\n')
            return result

    def color_refinement(self, dynamic_network=False):
        if getattr(self,'_checkpoint_loaded',False) and not self._checkpoint_trainable:
            raise RuntimeError('evaluation-only checkpoint cannot be optimized')
        if self.refine_iterations<=0:
            return
        self._refinement_tick = time.perf_counter()
        with torch.cuda.device(self.device):
            super().color_refinement(dynamic_network=dynamic_network)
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
        gs._rot_quat[dynamic_anchor] = quaternion_multiply(q.expand_as(gs._rot_quat[dynamic_anchor]),gs._rot_quat[dynamic_anchor])
        current = gs._delta_xyz[index]
        base = gs._xyz[gs.dygs]
        physical = base[supported]+current[supported]
        current[supported] = physical @ r.T+t-base[supported]
        for parameter,mask in ((gs._xyz,anchor),(gs._rotation,anchor),
                               (gs._rot_quat,dynamic_anchor),(current,supported)):
            for key in ('exp_avg','exp_avg_sq'):
                value = gs.optimizer.state.get(parameter,{}).get(key)
                if value is not None:
                    value[mask] = 0
        camera.R, camera.T = new_tcw[:3,:3].clone(),new_tcw[:3,3].clone()
        camera.world_view_transform = new_tcw.T.contiguous()
        camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
        camera.camera_center = torch.linalg.inv(new_tcw)[:3,3]
        camera.w2c = new_tcw.clone()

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
                 '_gmm_amp','_tstart','_rot_logits','_rot_quat')
        payload = {'schema':'flow4d-reference.v1','source':'Flow4DGS-SLAM@ecb4e94',
                   'source_commit':self.source_commit,'source_hashes':self.source_hashes,
                   'raft_sha256':getattr(self.flow,'weight_sha256',None),
                   'config':self.config,'options':self.options,'nframes':self.gaussians.nframes,
                   'state':{name:getattr(self.gaussians,name).detach().cpu() for name in names},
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
                              dynamic_candidate_fraction=float((~camera.motion_mask).float().mean()))
                error = (observed-rgb).square().sum(0)
                invalid = ~valid
                record.update(psnr_raw_full=masked_psnr(image,rgb),
                              psnr_observed_full=masked_psnr(observed,rgb),
                              psnr_observed_masked=masked_psnr(observed,rgb,mask),
                              ssim_observed=float(ssim(observed,rgb)),
                              psnr_static_candidate_observed=masked_psnr(observed,rgb,mask&camera.motion_mask[None]),
                              psnr_dynamic_candidate_observed=masked_psnr(observed,rgb,mask&~camera.motion_mask[None]),
                              psnr_invalid_depth_observed=masked_psnr(observed,rgb,invalid[None]),
                              invalid_depth_error_fraction=float(error[invalid].sum()/error.sum().clamp_min(1e-12)),
                              low_opacity_valid_fraction=float((package['opacity'][0][valid]<.9).float().mean()) if bool(valid.any()) else None)
                for label,candidate in (('static',camera.motion_mask),('dynamic',~camera.motion_mask)):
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
                    Image.fromarray(((~camera.motion_mask).cpu().numpy()*255).astype(np.uint8)).save(folder/f'{frame:06d}_motion.png')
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
