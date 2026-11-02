from src.motion_filter import MotionFilter
from src.frontend import Frontend 
from src.backend import Backend
import torch
from colorama import Fore, Style
from multiprocessing.connection import Connection
from src.utils.datasets import BaseDataset
from src.utils.Printer import Printer,FontColor
from src.utils.datasets import RGB_NoPose
from src.utils.eval_traj import kf_traj_eval, full_traj_eval
from src.utils.sys_timer import timer
from src.flow_droid.tracking.localization_runtime import flush_localization_events
import os
import time
from torch.utils.tensorboard import SummaryWriter

class Tracker:
    def __init__(self, slam, pipe:Connection, event_writer: SummaryWriter):
        self.cfg = slam.cfg
        flow_init = self.cfg.get('tracking', {}).get('localization_experiments', {}).get('flow_init', False)
        if flow_init and not self.cfg['tracking'].get('causal_tracking', False):
            raise ValueError('flow initialization requires causal tracking for every-input final poses')
        mapping = self.cfg.get('mapping', {})
        self.causal_pose_iterations = mapping.get('flow4d', {}).get('causal_pose_iterations', 0)
        if type(self.causal_pose_iterations) is not int or self.causal_pose_iterations < 0:
            raise ValueError('causal_pose_iterations must be a nonnegative integer')
        if self.causal_pose_iterations:
            from src.flow_droid.mapping.u2d_runtime import validate_flow4d_refinement
            validate_flow4d_refinement(mapping['flow4d'])
            if (not self.cfg['tracking'].get('causal_tracking', False)
                    or not mapping.get('enable') or mapping.get('backend') != 'flow4d'):
                raise ValueError('causal pose refinement requires causal tracking and enabled Flow4D mapping')
        self._last_refinement_sent = -1
        self.device = self.cfg['device']
        self.net = slam.droid_net
        self.video = slam.video
        self.verbose = slam.verbose
        self.pipe = pipe
        self.output = slam.save_dir
        self.event_writer = event_writer
        
        # filter incoming frames so that there is enough motion
        self.frontend_window = self.cfg['tracking']['frontend']['window']
        filter_thresh = self.cfg['tracking']['motion_filter']['thresh']
        self.motion_filter = MotionFilter(self.net, self.video, self.cfg, thresh=filter_thresh, device=self.device)
        self.enable_online_ba = self.cfg['tracking']['frontend']['enable_online_ba']
        # frontend process
        self.frontend = Frontend(self.net, self.video, self.cfg)
        self.online_ba = Backend(self.net,self.video, self.cfg)
        self.ba_freq = self.cfg['tracking']['backend']['ba_freq']
        self.finish_first_online_ba = False

        self.printer:Printer = slam.printer

        self.prev_kf_counter = 0
        self.causal_filler = slam.traj_filler if self.cfg['tracking'].get('causal_tracking',False) else None
        self.pose_journal = None
        self.flow_initializer = None
        if flow_init:
            from src.flow_droid.tracking.flow_initialization import FlowInitializer
            from src.flow_droid.tracking.geometric_frontend import get_geometry_frontend
            self.flow_initializer = FlowInitializer(get_geometry_frontend(self.video, self.cfg))

        # write the config to the event writer
        self.event_writer.add_text("config", str(self.cfg))

    def run(self, stream:BaseDataset):
        if self.causal_filler is None:
            return self._run(stream)
        from src.flow_droid.observability.trajectory import CausalPoseJournal
        with CausalPoseJournal(self.output,self.cfg) as journal:
            self.pose_journal = journal
            try:
                return self._run(stream)
            except BaseException as error:
                failed_frame = journal.pending
                pending = None if self.flow_initializer is None else self.flow_initializer.pending
                failure_details = {'error': str(error)}
                if pending is not None and pending['frame_id'] == journal.pending:
                    report = pending['report']
                    report['final_pose_source'] = 'failed'
                    failure_details['flow_initialization'] = report
                if failed_frame is not None:
                    journal.record(failed_frame,'failed',None,[],0.,**failure_details)
                if (self.causal_pose_iterations and failed_frame is not None
                        and self._last_refinement_sent != failed_frame):
                    self._refine_source(failed_frame, 'failed', None, [], None, error=str(error))
                raise
            finally:
                if self.flow_initializer is not None:
                    flush_localization_events(self.video)

    def _send_mapping(self, message):
        options=self.cfg.get('mapping',{}).get('flow4d',{})
        if (self.cfg.get('mapping',{}).get('backend')=='flow4d'
                and (options.get('observation_stride',0) or options.get('causal_pose_iterations',0))):
            # Mapper copies an owned snapshot while this process waits for ACK.
            torch.cuda.synchronize(self.device)
        self.pipe.send(message)

    def _mapping_reply(self):
        reply = self.pipe.recv()
        if not isinstance(reply, dict):
            return
        feedback = reply.get('pose_feedback') or ()
        if not feedback:
            return
        with self.video.get_lock():
            for index, pose in feedback:
                index = int(index)
                if index < 0 or index >= self.video.counter.value:
                    continue
                self.video.poses[index] = pose.to(self.video.device)
                self.video.npc_dirty[index] = True
                self.video.dirty[index] = True

    def _refine_source(self, frame, status, pose, references, uncertainty, **details):
        from src.flow_droid.mapping.causal_tracking import refinement_request, validate_refinement_reply
        request = refinement_request(frame, status, pose, references, uncertainty, **details)
        self._last_refinement_sent = int(frame)
        # This payload owns CPU copies. Never wait on the pipe while holding video's lock.
        self.pipe.send(request)
        return validate_refinement_reply(self.pipe.recv(), int(frame))

    def _run(self, stream:BaseDataset):
        '''
        Trigger the tracking process.
        1. check whether there is enough motion between the current frame and last keyframe by motion_filter
        2. use frontend to do local bundle adjustment, to estimate camera pose and depth image, 
            also delete the current keyframe if it is too close to the previous keyframe after local BA.
        3. run online global BA periodically by backend
        4. send the estimated pose and depth to mapper, 
            and wait until the mapper finish its current mapping optimization.
        '''
        prev_kf_idx = 0
        curr_kf_idx = 0
        prev_ba_idx = 0

        intrinsic = stream.get_intrinsic()
        # for (timestamp, image, _, _) in tqdm(stream):
        for i in range(len(stream)):        # iterate through the stream
            step_started, mapping_wait = time.perf_counter(),0.
            if self.pose_journal is not None:
                self.pose_journal.begin_frame(i)
            timestamp, image, sensor_depth, _ = stream[i]
            with torch.no_grad():
                starting_count = self.video.counter.value

                ### check there is enough motion
                with timer.section("Tracking"):
                    flow_options = {'flow_initializer': self.flow_initializer} if self.flow_initializer is not None else {}
                    force_to_add_keyframe = self.motion_filter.track(timestamp, image, intrinsic, sensor_depth=sensor_depth, **flow_options)
                    # local bundle adjustment
                    self.frontend(force_to_add_keyframe, self.event_writer)

                # visualize the affine weights
                if self.video.enable_affine_transform and self.cfg['debug']:
                    self.event_writer.add_scalar("affine_weights/max", self.video.affine_weights.max(), timestamp)
                    self.event_writer.add_scalar("affine_weights/min", self.video.affine_weights.min(), timestamp)
                    self.event_writer.add_scalar("affine_weights/mean", self.video.affine_weights.mean(), timestamp)
                    self.event_writer.add_scalar("affine_weights/std", self.video.affine_weights.std(), timestamp)
                    # visualize the affine weights for each feature every 50 features
                    for feat_idx in range(self.video.affine_weights.shape[0]//50):
                        self.event_writer.add_scalar(f"affine_weights/feat{feat_idx*50}", self.video.affine_weights[feat_idx*50], timestamp)

                if self.cfg['tracking']["uncertainty_params"]['visualize'] and self.cfg['debug']:
                    if not isinstance(stream, RGB_NoPose) and self.video.counter.value > self.prev_kf_counter and self.frontend.is_initialized:
                        try:
                            pose_file_pth = f"{self.output}/traj_all/poses_{self.video.counter.value:03d}.npz"
                            os.makedirs(os.path.dirname(pose_file_pth), exist_ok=True)
                            self.video.save_poses(pose_file_pth)
                            ate_statistics, global_scale, r_a, t_a = kf_traj_eval(
                                pose_file_pth,
                                f"{self.output}/traj_all",
                                f"{i:05d}_N_{self.video.counter.value:03d}_kf_traj",
                                stream,
                                None, # self.logger,
                                self.printer,
                            )
                            self.event_writer.add_scalar("ate_statistics/ate", ate_statistics['rmse'], timestamp)
                            self.event_writer.add_scalar("ate_statistics/global_scale", global_scale, timestamp)

                        except Exception as e:
                            self.printer.print(e, FontColor.ERROR)
                        
                        self.prev_kf_counter = self.video.counter.value

                if (starting_count < self.video.counter.value) and self.cfg['mapping']['full_resolution']:
                    if self.motion_filter.uncertainty_aware:
                        img_full = stream.get_color_full_resol(i)
                        self.motion_filter.get_img_feature(timestamp,img_full,suffix='full')
            curr_kf_idx = self.video.counter.value - 1
            mapping_message = None
            
            if curr_kf_idx != prev_kf_idx and self.frontend.is_initialized:
                if self.video.counter.value == self.frontend.warmup:
                    # initialize the second stage of the frontend
                    self.frontend.initialize_second_stage(self.event_writer)
                    ## We just finish the initialization
                    if self.cfg['mapping']['enable']:
                        message = {"is_keyframe":True, "video_idx":curr_kf_idx,
                                        "timestamp":timestamp, "just_initialized": True, 
                                        "end":False}
                        if self.causal_pose_iterations:
                            mapping_message = message
                        else:
                            self._send_mapping(message)
                            wait_started = time.perf_counter()
                            self._mapping_reply()
                            mapping_wait += time.perf_counter()-wait_started
                else:
                    if self.enable_online_ba and curr_kf_idx >= prev_ba_idx + self.ba_freq:
                        with timer.section("Online BA"):
                            # run online global BA every {self.ba_freq} keyframes (here, we set as 20 keyframes)
                            self.printer.print(f"Online BA at {curr_kf_idx}th keyframe, frame index: {timestamp}",FontColor.TRACKER)
                            if not self.finish_first_online_ba:
                                self.online_ba.dense_ba(2, 
                                        enable_update_uncer=self.frontend.enable_opt_dyn_mask, 
                                        enable_udba=self.frontend.enable_opt_dyn_mask)
                                self.finish_first_online_ba = True
                            else:
                                self.online_ba.dense_ba(2, enable_update_uncer=False, enable_udba=self.frontend.enable_opt_dyn_mask)
                        prev_ba_idx = curr_kf_idx
                    # inform the mapper that the estimation of current pose and depth is finished
                    if self.cfg['mapping']['enable']:
                        message = {"is_keyframe":True, "video_idx":curr_kf_idx,
                                        "timestamp":timestamp, "just_initialized": False, 
                                        "end":False}
                        if self.causal_pose_iterations:
                            mapping_message = message
                        else:
                            self._send_mapping(message)
                            wait_started = time.perf_counter()
                            self._mapping_reply()
                            mapping_wait += time.perf_counter()-wait_started

            prev_kf_idx = curr_kf_idx
            if self.pose_journal is not None:
                references,pose,status = [],None,'warmup'
                uncertainty = None
                flow_details = {}
                if self.frontend.is_initialized:
                    if int(self.video.timestamp[curr_kf_idx]) == timestamp:
                        pose,status = self.video.get_pose(curr_kf_idx,self.device),'tracked_keyframe'
                        if self.causal_pose_iterations:
                            with self.video.get_lock():
                                uncertainty = (self.video.uncertainties[curr_kf_idx].detach().cpu().clone()
                                               if hasattr(self.video, 'uncertainties') else None)
                    else:
                        seed_options = {}
                        if self.flow_initializer is not None:
                            seed = self.motion_filter.flow_initial_w2c
                            seed_options['initial_w2c'] = seed
                            seed_name = 'flow_init' if seed is not None else 'legacy'
                            self.motion_filter.flow_initialization_report.update(
                                scratch_seed=seed_name, seed_used=seed_name)
                        if self.causal_pose_iterations:
                            seed_options['return_uncertainty'] = True
                        estimate = self.causal_filler.estimate_causal(
                            timestamp,image,intrinsic,self.motion_filter.current_features,**seed_options)
                        if self.causal_pose_iterations:
                            pose,references,uncertainty = estimate
                        else:
                            pose,references = estimate
                        status = 'tracked_local'
                    if self.flow_initializer is not None:
                        self.flow_initializer.observe(timestamp, torch.linalg.inv(pose), status)
                    pose = pose.detach().cpu().numpy()
                elif self.flow_initializer is not None:
                    self.flow_initializer.observe(timestamp, None, status)
                if self.flow_initializer is not None:
                    flow_details['flow_initialization'] = self.motion_filter.flow_initialization_report
                self.pose_journal.record(timestamp,status,pose,references,
                    time.perf_counter()-step_started-mapping_wait,
                    mapping_wait_seconds=mapping_wait,keyframe_count=self.video.counter.value,
                    last_depth_prior=getattr(self.motion_filter,'last_prior_stats',None),**flow_details)
                if self.causal_pose_iterations:
                    self._refine_source(timestamp, status, pose, references, uncertainty)
            if mapping_message is not None:
                self._send_mapping(mapping_message)
                self._mapping_reply()
            flush_localization_events(self.video)
            self.printer.update_pbar()

        self._send_mapping({"is_keyframe":True, "video_idx":None,
                        "timestamp":None, "just_initialized": False, 
                        "end":True})


