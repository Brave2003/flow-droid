"""Opt-in host timing for the upstream DROID-W mapping processes.

Imported by an isolated copy of the official entrypoint. Does not modify the
upstream repository or synchronize CUDA. Stage intervals can overlap.
"""
import functools
import json
import os
import time
import uuid


def summarize_events(events):
    starts = {}
    totals = {}
    for event in events:
        kind = event.get('event')
        if kind == 'visualization_skipped':
            continue
        key = (event['pid'], event['id'])
        if kind == 'start':
            if key in starts:
                raise ValueError('duplicate stage start')
            starts[key] = event
        elif kind == 'end':
            start = starts.pop(key, None)
            if start is None or start['phase'] != event['phase'] or not event.get('ok'):
                raise ValueError('unpaired or failed stage')
            elapsed = (event['mono_ns'] - start['mono_ns']) / 1e9
            if elapsed < 0:
                raise ValueError('negative stage interval')
            stats = totals.setdefault(event['phase'], {'count': 0, 'total_wall_seconds': 0.0})
            stats['count'] += 1
            stats['total_wall_seconds'] += elapsed
        else:
            raise ValueError(f'unknown stage event: {kind}')
    if starts:
        raise ValueError('unfinished stage intervals')
    return totals


def emit(event):
    path = os.environ.get('DROIDW_STAGE_LOG')
    if not path:
        raise RuntimeError('DROIDW_STAGE_LOG must point to an experiment-specific file')
    data = (json.dumps(event, separators=(',', ':')) + '\n').encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if os.write(fd, data) != len(data):
            raise OSError('incomplete timing event write')
    finally:
        os.close(fd)


def timed(phase, original):
    @functools.wraps(original)
    def run(*args, **kwargs):
        ident = uuid.uuid4().hex
        base = {'phase': phase, 'id': ident, 'pid': os.getpid()}
        emit(dict(base, event='start', mono_ns=time.monotonic_ns(), wall_ns=time.time_ns()))
        ok = False
        try:
            result = original(*args, **kwargs)
            ok = True
            return result
        finally:
            emit(dict(base, event='end', mono_ns=time.monotonic_ns(), wall_ns=time.time_ns(), ok=ok))
    return run


def install():
    from src.mapper import Mapper
    from src.slam import SLAM

    SLAM.tracking = timed('tracking', SLAM.tracking)
    Mapper.run = timed('incremental_mapping_including_wait', Mapper.run)
    Mapper.initialize_mapper = timed('mapping_initialization', Mapper.initialize_mapper)
    Mapper._map_frame = timed('mapping_frame_update', Mapper._map_frame)
    Mapper.final_refine = timed('final_refinement', Mapper.final_refine)

    def skip_figures(self, *args, **kwargs):
        emit({'event': 'visualization_skipped', 'pid': os.getpid(),
              'wall_ns': time.time_ns(), 'reason': 'numerical results requested'})

    Mapper.save_all_kf_figs = skip_figures
