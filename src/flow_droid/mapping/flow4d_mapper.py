"""Adapter for the existing DROID tracker pipe and the shared Flow4D backend."""
from pathlib import Path
import copy
import json
import time

import torch

from src.utils.camera_utils import Camera
from src.utils.datasets import get_dataset
from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
from .flow4d_backend import Flow4DBackend, static_motion_mask


def projection_for_dataset(reader):
    return getProjectionMatrix2(znear=.01,zfar=100.,fx=reader.fx,fy=reader.fy,
                  cx=reader.cx,cy=reader.cy,W=reader.W_out,H=reader.H_out).T


class Flow4DMapper:
    def __init__(self, slam, pipe):
        self.config, self.video, self.pipe = slam.cfg,slam.video,pipe
        self.device = torch.device(self.config['mapping']['flow4d'].get('device',self.config['device']))
        self.save_dir = Path(slam.save_dir)
        self.reader = get_dataset(self.config,device=self.device,
                                  rectify_depth=self.config['mapping']['flow4d'].get('rectify_depth'))
        self.backend = Flow4DBackend(self.config['mapping']['flow4d'],self.device,
                                     self.save_dir/'flow4d',nframes=len(self.reader))
        self.gaussians = self.backend.gaussians
        self.frame_idxs, self.video_idxs = [],[]
        self.cameras = {}
        self.projection = projection_for_dataset(self.reader).to(self.device)
        self.observation_stride=int(self.backend.options.get('observation_stride',0))
        self.pose_feedback = bool(self.backend.options.get('pose_feedback', False))
        self.defer_refinement = bool(self.backend.options.get('defer_refinement', False))
        self._final_refine_status = 'pending'
        self.causal_tracking = None
        if self.backend.options.get('causal_pose_iterations', 0):
            from .causal_tracking import CausalMapTracking
            self.causal_tracking = CausalMapTracking(self.save_dir, self.config)
        self.extra_observations={}
        self.observation_journal=None
        if self.observation_stride:
            from ..observability.mapping import MappingObservationJournal
            self.observation_journal=MappingObservationJournal(self.backend.output)
            self.pose_net=copy.deepcopy(slam.droid_net).to(self.device).eval().requires_grad_(False)

    def _release_unused_cuda_cache(self):
        """Return only unused allocator blocks at finished mapper work boundaries."""
        if (self.backend.options.get('memory_efficient', False)
                and self.device.type == 'cuda'):
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()

    def _map(self, video_idx, snapshot=None):
        from lietorch import SE3
        for old_index,old_frame in zip(self.video_idxs,self.frame_idxs):
            revised = (SE3(snapshot.poses[old_index]).matrix() if snapshot is not None else
                       torch.linalg.inv(self.video.get_pose(old_index,self.device)).detach())
            self.backend.revise_source_pose(old_frame,revised)
            if snapshot is not None:
                u=snapshot.uncertainties[old_index]
            else:
                with self.video.get_lock():
                    u = self.video.uncertainties[old_index].detach().to(self.device).clone()
            old = self.backend.viewpoints[old_frame]
            if getattr(self.backend, 'nonrigid_evidence', False):
                self.backend.update_evidence_uncertainty(old_frame, u, snapshot.available_frame if snapshot is not None else int(self.video.timestamp[video_idx]))
            elif self.backend.options.get('mask_source') not in ('yolo', 'none'):
                old.motion_mask = static_motion_mask(u,old.depth.shape,
                                    float(self.backend.options.get('u_threshold',.7)))
        if snapshot is not None:
            self._revise_observations(snapshot)
        if getattr(self.backend, 'nonrigid_evidence', False):
            self.backend.refresh_revised_evidence(snapshot.available_frame if snapshot is not None else int(self.video.timestamp[video_idx]))
        frame = int(snapshot.timestamps[video_idx] if snapshot is not None else self.video.timestamp[video_idx])
        if snapshot is not None and self.frame_idxs and self.observation_stride:
            self._extra_nodes(self.video_idxs[-1],video_idx,snapshot)
        pose = (SE3(snapshot.poses[video_idx]).matrix() if snapshot is not None else
                torch.linalg.inv(self.video.get_pose(video_idx,self.device)).detach())
        if snapshot is not None:
            uncertainty=snapshot.uncertainties[video_idx]
        else:
            with self.video.get_lock():
                uncertainty=self.video.uncertainties[video_idx].detach().to(self.device).clone()
        camera=self._map_node(frame,pose,uncertainty,snapshot,kind='keyframe')
        self._release_unused_cuda_cache()
        self.cameras[video_idx] = camera
        self.frame_idxs.append(frame)
        self.video_idxs.append(video_idx)

    def _pose_feedback(self):
        if not self.pose_feedback:
            return None
        from lietorch import SE3
        selected = self.backend.current_window or self.frame_idxs[-3:]
        frame_to_video = dict(zip(self.frame_idxs, self.video_idxs))
        result = []
        for frame in selected:
            if frame not in self.backend.viewpoints or frame not in frame_to_video:
                continue
            camera = self.backend.viewpoints[frame]
            active = camera.w2c.detach().to(self.device)
            camera.source_w2c = active.clone()
            result.append((int(frame_to_video[frame]), SE3(active).data.detach().cpu()))
        return result

    def sync_after_frontend_ba(self):
        """Apply post-tracker global BA poses before map refinement."""
        for video_idx, frame in zip(self.video_idxs, self.frame_idxs):
            revised = torch.linalg.inv(self.video.get_pose(video_idx, self.device)).detach()
            self.backend.revise_source_pose(frame, revised)
        if not self.extra_observations:
            return
        from .delayed import revised_observation_pose
        from .observations import warp_uncertainty
        with self.video.get_lock():
            poses = self.video.poses[:self.video.counter.value].detach().to(self.device).clone()
            uncertainties = self.video.uncertainties[:self.video.counter.value].detach().to(self.device).clone()
        for frame, item in self.extra_observations.items():
            left, right = item['left'], item['right']
            pose = revised_observation_pose(
                item['base_c2w'], item['original_left'], item['original_right'],
                poses[left], poses[right], item['weight'])
            self.backend.revise_source_pose(frame, torch.linalg.inv(pose))
            uncertainty = warp_uncertainty(
                uncertainties[left], item['flow'].to(self.device), preserve_unknown=getattr(self.backend, 'temporal_motion_support', False))
            if getattr(self.backend, 'nonrigid_evidence', False):
                self.backend.update_evidence_uncertainty(frame, uncertainty, int(right))
            elif self.backend.options.get('mask_source') not in ('yolo', 'none'):
                camera = self.backend.viewpoints[frame]
                camera.motion_mask = static_motion_mask(
                    uncertainty, camera.depth.shape,
                    float(self.backend.options.get('u_threshold', .7)))

    def _map_node(self, frame, pose, uncertainty, snapshot, *, kind, **fields):
        record=dict(kind=kind,**fields)
        if self.observation_journal is not None:
            record.update(available_frame_id=snapshot.available_frame,
                          delay_frames=snapshot.available_frame-frame)
            self.observation_journal.record(frame,'started',**record)
        started=time.perf_counter()
        try:
            _,rgb,depth,_ = self.reader[frame]
            camera = Camera(frame,rgb.squeeze(0).to(self.device),depth.cpu().numpy(),pose,
                            self.projection,self.reader.fx,self.reader.fy,self.reader.cx,self.reader.cy,
                            self.reader.fovx,self.reader.fovy,self.reader.H_out,self.reader.W_out,
                            device=self.device)
            camera.update_RT(pose[:3,:3],pose[:3,3])
            causal = getattr(self, 'causal_tracking', None)
            if causal is not None:
                camera.source_w2c = pose.detach().clone()
                camera.mapping_active_w2c = causal.active_for_insertion(frame, pose)
                if frame in causal.causal_sources:
                    camera.causal_source_w2c = causal.causal_sources[frame].to(pose).clone()
            if getattr(self.backend, 'nonrigid_evidence', False):
                camera.evidence_available_frame = snapshot.available_frame if snapshot is not None else frame
            result = self.backend.step(frame,camera,rgb.squeeze(0),depth,uncertainty)
        except BaseException as exc:
            if self.observation_journal is not None:
                self.observation_journal.record(frame,'failed',error=repr(exc),**record)
            raise
        if self.observation_journal is not None:
            active = self.backend.viewpoints[frame].w2c.detach().cpu().tolist()
            self.observation_journal.record(frame,'completed',seconds=time.perf_counter()-started,
                w2c=pose.detach().cpu().tolist(),source_w2c=pose.detach().cpu().tolist(),
                active_w2c=active,prebirth_pose=result.get('prebirth_pose'),**record)
        if self.backend.options.get('memory_efficient',False):
            # Backend already owns a CPU RGB archive. Keep compatibility cameras
            # for trajectory consumers without retaining a second GPU image.
            camera.original_image=camera.original_image.detach().cpu()
            if torch.is_tensor(camera.grad_mask):
                camera.grad_mask=camera.grad_mask.detach().cpu()
        return camera

    def _refine_frame(self, request):
        """Read calibrated RGB-D at this exact input; only its temporary camera is fitted."""
        frame = request['frame_id']
        pose = torch.linalg.inv(request['source_c2w'].to(self.device))
        _, rgb, depth, _ = self.reader[frame]
        camera = Camera(frame, rgb.squeeze(0).to(self.device), depth.cpu().numpy(), pose,
            self.projection, self.reader.fx, self.reader.fy, self.reader.cx, self.reader.cy,
            self.reader.fovx, self.reader.fovy, self.reader.H_out, self.reader.W_out, device=self.device)
        camera.update_RT(pose[:3, :3], pose[:3, 3])
        return self.backend.refine_causal_pose(frame, camera, rgb.squeeze(0), depth, request['uncertainty'])

    def _extra_nodes(self, left, right, snapshot):
        from src.trajectory_filler import PoseTrajectoryFiller
        from .observations import warp_uncertainty
        filler=PoseTrajectoryFiller(snapshot.video.cfg,self.pose_net,snapshot.video,
                                    self.video.printer,device=str(self.device))
        lo,hi=int(snapshot.timestamps[left]),int(snapshot.timestamps[right])
        for frame in range(lo+1,hi):
            if frame%self.observation_stride!=1%self.observation_stride:continue
            started=time.perf_counter()
            self.observation_journal.record(frame,'pose_started',references=[lo,hi],
                                            available_frame_id=snapshot.available_frame)
            try:
                _,rgb,_,_=self.reader[frame]
                pose,refs=filler.estimate_intermediate(frame,rgb,self.reader.get_intrinsic())
                self._release_unused_cuda_cache()
                if refs!=[lo,hi] or not bool(torch.isfinite(pose).all()):
                    raise ValueError('invalid intermediate mapping pose/references')
                _,past,_,_=self.reader[lo]
                flow=self.backend.flow(rgb.squeeze(0),past.squeeze(0))
                if self.backend.work_stats:
                    self.backend.work_stats.counts['delayed_observation_flow_calls'] += 1
                uncertainty=warp_uncertainty(snapshot.uncertainties[left],flow, preserve_unknown=getattr(self.backend, 'temporal_motion_support', False))
                seconds=time.perf_counter()-started
            except BaseException as exc:
                self.observation_journal.record(frame,'failed',references=[lo,hi],
                    available_frame_id=snapshot.available_frame,error=repr(exc))
                raise
            self._map_node(frame,torch.linalg.inv(pose),uncertainty,snapshot,kind='additional',
                           references=refs,pose_uncertainty_seconds=seconds)
            self.extra_observations[frame]=dict(left=left,right=right,
                original_left=snapshot.poses[left].clone(),original_right=snapshot.poses[right].clone(),
                base_c2w=pose.clone(),weight=(frame-lo)/(hi-lo),flow=flow.cpu())
            self._release_unused_cuda_cache()

    def _revise_observations(self, snapshot):
        from .delayed import revised_observation_pose
        from .observations import warp_uncertainty
        for frame,item in self.extra_observations.items():
            left,right=item['left'],item['right']
            pose=revised_observation_pose(item['base_c2w'],item['original_left'],item['original_right'],
                snapshot.poses[left],snapshot.poses[right],item['weight'])
            self.backend.revise_source_pose(frame,torch.linalg.inv(pose))
            uncertainty=warp_uncertainty(snapshot.uncertainties[left],item['flow'].to(self.device), preserve_unknown=getattr(self.backend, 'temporal_motion_support', False))
            if getattr(self.backend, 'nonrigid_evidence', False):
                self.backend.update_evidence_uncertainty(frame, uncertainty, snapshot.available_frame)
            elif self.backend.options.get('mask_source') not in ('yolo', 'none'):
                self.backend.viewpoints[frame].motion_mask=static_motion_mask(uncertainty,
                    self.backend.viewpoints[frame].depth.shape,float(self.backend.options.get('u_threshold',.7)))

    def run(self):
        try:
            self._run()
        finally:
            if self.observation_journal is not None:self.observation_journal.close()
            if self.causal_tracking is not None:self.causal_tracking.close()

    def _run(self):
        from .delayed import ready_keyframes,capture_snapshot
        pending, init_end, initialized = [],None,False
        with torch.cuda.device(self.device):
            while True:
                message = self.pipe.recv()
                causal = getattr(self, 'causal_tracking', None)
                if message.get('type') == 'refine_frame':
                    if causal is None:
                        raise ValueError('refine_frame requires causal_pose_iterations')
                    self.pipe.send(causal.refine(message, self._refine_frame))
                    continue
                end=message['end']
                if message['just_initialized']:
                    init_end=int(message['video_idx'])
                elif not end:
                    pending.append(int(message['video_idx']))
                ready,pending,initialized=ready_keyframes(pending,init_end,initialized,end)
                snapshot=None
                if (self.observation_stride or causal is not None) and ready:
                    indices=sorted(set(ready+self.video_idxs[-1:]))
                    available=len(self.reader)-1 if end else int(message['timestamp'])
                    snapshot=capture_snapshot(self.video,indices,available,self.device)
                if not end and not self.pose_feedback:self.pipe.send('continue')
                for index in ready:self._map(index,snapshot)
                if causal is not None and ready:
                    if self.device.type == 'cuda':torch.cuda.synchronize(self.device)
                    causal.observe_mapping(list(self.backend.viewpoints), snapshot.available_frame,
                        static_gaussians=int((~self.gaussians.dygs).sum()),
                        dynamic_gaussians=int(self.gaussians.dygs.sum()))
                snapshot = None
                if ready:
                    self._release_unused_cuda_cache()
                if not end and self.pose_feedback:
                    self.pipe.send({'type':'continue','pose_feedback':self._pose_feedback()})
                if end:
                    if causal is not None:causal.finish(len(self.reader))
                    if self.observation_journal is not None:
                        self.observation_journal.selection(len(self.reader),set(self.frame_idxs),set(self.extra_observations))
                        if self.frame_idxs and self.frame_idxs[-1]<len(self.reader)-1:
                            self.observation_journal.record(self.frame_idxs[-1]+1,'tail_no_bracket',
                                end_frame_id=len(self.reader)-1)
                    self.backend.save('before_refine.pt')
                    self.backend.save()
                    self.backend.evaluate('before_refine',ground_truth=self.reader.poses)
                    return

    def save_all_kf_figs(self, *args, **kwargs):
        # Already exported before/after refinement inside the same mapping process.
        return

    def final_refine(self, iters=None):
        """Run the final stage once, on the online backend and its Adam state."""
        from .u2d_runtime import validate_flow4d_refinement
        from src.utils.common import setup_seed

        backend = self.backend
        status = getattr(self, '_final_refine_status', 'pending')
        if status == 'complete':
            return
        if status in ('running', 'failed'):
            raise RuntimeError(f'final_refine is {status}; start a fresh run instead of repeating optimization')
        if backend.refinement_completed:
            raise RuntimeError('refinement already optimized but final-stage completion is unverified')
        iterations = backend.refine_iterations if iters is None else iters
        seed = backend.options.get('refine_seed', self.config['setup_seed'])
        validate_flow4d_refinement({**backend.options,
                                   'refine_iterations': iterations, 'refine_seed': seed})
        if not int(iterations):
            return
        if not backend.viewpoints:
            raise ValueError('final refinement requires saved training views')

        online_options = copy.deepcopy(backend.options)
        if self.config.get('tracking', {}).get('backend', {}).get('final_ba', False):
            self.sync_after_frontend_ba()
        backend.refine_iterations = int(iterations)
        backend.isotropic_weight = float(backend.options.get(
            'refine_isotropic_weight', backend.isotropic_weight))
        backend.options.update(refine_iterations=backend.refine_iterations,
                               isotropic_weight=backend.isotropic_weight,
                               refine_seed=int(seed))
        setup_seed(int(seed))
        started = time.perf_counter()
        self._final_refine_status = 'running'
        try:
            backend.color_refinement(dynamic_network='offset')
            backend.save()
            backend.evaluate('after_refine', ground_truth=self.reader.poses)
            manifest = dict(status='complete', mode='automatic final_refine, same online backend',
                            iterations=backend.refine_iterations, seed=int(seed),
                            training_frame_ids=list(backend.viewpoints),
                            online_options=online_options, effective_options=backend.options,
                            source_commit=backend.source_commit, source_hashes=backend.source_hashes,
                            ground_truth_usage='evaluation only',
                            seconds=time.perf_counter() - started)
            temporary = backend.output / 'final_refine_manifest.json.tmp'
            temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
            temporary.replace(backend.output / 'final_refine_manifest.json')
        except BaseException:
            self._final_refine_status = 'failed'
            raise
        self._final_refine_status = 'complete'

    def close_visualization(self, *args, **kwargs):
        return
