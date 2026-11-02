"""CPU-owned per-input requests and strict past-map provenance.

Only the mapper calls the numerical solver. Its ordinary map-event boundary
advances the version and information horizon, including pose/mask revisions.
"""
import time

import torch

from ..evaluation.trajectory import validate_poses
from ..observability.refined import RefinedPoseJournal


def refinement_request(frame, source_status, source_c2w, references, uncertainty, **details):
    if isinstance(frame, bool) or int(frame) != frame or frame < 0:
        raise ValueError('refinement frame must be a nonnegative integer')
    frame = int(frame)
    if source_status not in ('warmup', 'failed', 'tracked_keyframe', 'tracked_local'):
        raise ValueError('unknown causal source status')
    if source_status.startswith('tracked_') != (source_c2w is not None):
        raise ValueError('only tracked sources may have poses')
    if any(reference < 0 or reference >= frame for reference in references):
        raise ValueError('causal references must precede the input')
    source = None
    if source_c2w is not None:
        source = torch.as_tensor(source_c2w).detach().cpu().clone()
        validate_poses(source.numpy()[None])
    mask = None if uncertainty is None else torch.as_tensor(uncertainty).detach().cpu().clone()
    return dict(type='refine_frame', frame_id=frame, source_status=source_status,
                source_c2w=source, references=list(references), uncertainty=mask,
                submitted_at=time.perf_counter(), **details)


def validate_refinement_reply(reply, frame):
    if (not isinstance(reply, dict) or reply.get('type') != 'refine_frame_done'
            or reply.get('frame_id') != frame or 'pose_feedback' in reply):
        raise ValueError('invalid typed refine_frame_done acknowledgement')
    return reply


class CausalMapTracking:
    def __init__(self, output, config):
        self.journal = RefinedPoseJournal(output, config)
        self.map_version, self.map_information_horizon = 0, None
        self.max_observation_frame = None
        self.static_gaussians = self.dynamic_gaussians = 0
        self.map_completed_at = None
        self.corrections, self.causal_sources = {}, {}

    def observe_mapping(self, frame_ids, information_available_frame, *, static_gaussians, dynamic_gaussians):
        if not frame_ids:
            return
        observation = max(int(frame) for frame in frame_ids)
        available = int(information_available_frame)
        if observation > available:
            raise ValueError('map observations cannot exceed their information horizon')
        self.max_observation_frame = max(observation, self.max_observation_frame or 0)
        self.map_information_horizon = max(available, self.map_information_horizon or 0)
        self.static_gaussians, self.dynamic_gaussians = int(static_gaussians), int(dynamic_gaussians)
        self.map_version += 1
        self.map_completed_at = time.perf_counter()

    def refine(self, request, solve):
        started = time.perf_counter()
        if request.get('type') != 'refine_frame':
            raise ValueError('expected a typed refine_frame request')
        frame = request['frame_id']
        if frame <= self.journal.last_frame:
            raise ValueError('duplicate or out-of-order refinement input')
        owned = refinement_request(frame, request['source_status'], request['source_c2w'],
                                   request['references'], request['uncertainty'])
        source = owned['source_c2w']
        status, reason = owned['source_status'], None
        if source is not None:
            if self.map_information_horizon is None:
                reason = 'no_map'
            elif self.map_information_horizon >= frame or self.max_observation_frame >= frame:
                reason = 'map_not_past'
            elif not self.static_gaussians:
                reason = 'no_static_map'
            elif owned['uncertainty'] is None:
                reason = 'missing_mask'
            elif not bool(torch.isfinite(owned['uncertainty']).any()):
                reason = 'unknown_support'
        diagnostic = dict(status='fallback' if source is not None else status, fallback=reason,
                          updates=0, render_calls=0, support_pixels=0)
        selected = source
        if source is not None and reason is None:
            active_w2c, diagnostic = solve(owned)
            diagnostic = dict(diagnostic)
            if diagnostic.get('fallback') is None and diagnostic['status'] in ('optimized', 'unchanged'):
                selected = torch.linalg.inv(active_w2c.detach().cpu()).clone()
                try:
                    validate_poses(selected.numpy()[None])
                except ValueError:
                    selected = source
                    diagnostic.update(status='fallback', fallback='invalid_refined_pose')
            else:
                if diagnostic.get('fallback') is None:
                    diagnostic['fallback'] = 'unsupported_camera_solve'
        if source is not None:
            status = 'refined' if diagnostic.get('fallback') is None and diagnostic['status'] in ('optimized', 'unchanged') else 'fallback'
            if status == 'fallback':
                selected = source
            source_w2c = torch.linalg.inv(source)
            self.causal_sources[frame] = source_w2c.clone()
            self.corrections[frame] = ((torch.linalg.inv(selected) @ source).clone()
                                      if status == 'refined' else torch.eye(4, dtype=source.dtype))
        mask = owned['uncertainty']
        known = torch.isfinite(mask) if mask is not None else None
        diagnostic['solver_seconds'] = diagnostic.get('seconds')
        diagnostic.update(pose_provenance='per_input_immutable_causal_source_static_map',
            source_references=owned['references'], source_available_frame=frame,
            refinement_available_frame=frame, source_selected=status != 'refined',
            queue_wait_seconds=max(0., started - request.get('submitted_at', started)),
            seconds=time.perf_counter() - started,
            map_age_frames=None if self.map_information_horizon is None else frame - self.map_information_horizon,
            map_completed_monotonic_seconds=self.map_completed_at,
            max_observation_frame=self.max_observation_frame,
            uncertainty_provenance='inherited_causal_solver_uncertainty',
            uncertainty_pixels=0 if mask is None else mask.numel(),
            uncertainty_known_pixels=0 if known is None else int(known.sum()),
            static_map_gaussians=self.static_gaussians, dynamic_map_gaussians=self.dynamic_gaussians)
        if 'error' in request:
            diagnostic['error'] = request['error']
        row = dict(frame_id=int(frame), source_status=owned['source_status'], status=status,
                   source_c2w=None if source is None else source.tolist(),
                   c2w=None if selected is None else selected.tolist(),
                   map_information_horizon=self.map_information_horizon, map_version=self.map_version,
                   available_frame_id=int(frame), refinement=diagnostic)
        self.journal.record(row)
        return dict(type='refine_frame_done', **row)

    def active_for_insertion(self, frame, mapper_source_w2c):
        correction = self.corrections.get(frame)
        if correction is None:
            return mapper_source_w2c.detach().clone()
        return correction.to(mapper_source_w2c) @ mapper_source_w2c.detach()

    def finish(self, expected_inputs):
        self.journal.finish(expected_inputs)

    def close(self):
        self.journal.close()
