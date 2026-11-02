"""Sensor ownership and journals for opt-in localization experiments."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def localization_enabled(cfg):
    options = cfg.get('tracking', {}).get('localization_experiments', {})
    return any(bool(options.get(key, False))
               for key in ('bootstrap', 'ba_weights', 'information_keyframes', 'flow_init'))


def information_enabled(cfg):
    return bool(cfg.get('tracking', {}).get('localization_experiments', {})
                .get('information_keyframes', False))


def store_sensor_depth(video, timestamp, measured_depth, image_shape):
    if not localization_enabled(getattr(video, 'cfg', {})):
        return
    if not hasattr(video, 'localization_sensor_depths'):
        video.localization_sensor_depths = {}
    if measured_depth is None:
        return
    depth = torch.as_tensor(measured_depth).detach().float().squeeze()
    if depth.ndim != 2:
        raise ValueError('localization requires HW measured sensor depth')
    if tuple(depth.shape) != tuple(image_shape):
        depth = F.interpolate(depth[None, None], tuple(image_shape), mode='nearest')[0, 0]
    depth = torch.where(torch.isfinite(depth) & (depth > .01), depth, 0.)
    video.localization_sensor_depths[int(timestamp)] = depth.cpu().clone()


def information_candidate(video, timestamp, image, legacy_motion, threshold, forced):
    from .geometric_frontend import get_geometry_frontend
    from .information_keyframes import keyframe_decision
    last = video.counter.value - 1
    reference = int(video.timestamp[last].item())
    depths = getattr(video, 'localization_sensor_depths', {})
    helper = get_geometry_frontend(video, video.cfg)
    evidence = helper.pair_evidence(video.images[last], image,
        depths.get(reference), depths.get(int(timestamp)),
        video.intrinsics[last].detach().cpu() * float(video.down_scale),
        key=(reference, int(timestamp)))
    keep, record = keyframe_decision(legacy_motion, threshold, evidence,
                                     forced=forced, down_scale=video.down_scale)
    record.update(method='information_keyframe', frame_id=int(timestamp),
                  reference_frame_id=reference)
    video.localization_candidate_information = record
    if 'support_pixels' in record:
        if not hasattr(video, 'localization_static_masks'):
            video.localization_static_masks = {}
        mask = (evidence['support'] & ~evidence['conflict']
                & (evidence['static_reliability'] > .5))
        video.localization_static_masks[reference] = mask.detach().cpu()
    helper.events.append(record)
    return keep


def flush_localization_events(video):
    helper = getattr(video, '_localization_geometry_frontend', None)
    if helper is None or not helper.events:
        return
    path = Path(video.output) / 'localization_events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        for event in helper.events:
            handle.write(json.dumps(event, allow_nan=False) + '\n')
    helper.events.clear()
