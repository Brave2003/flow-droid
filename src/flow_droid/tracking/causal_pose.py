"""Past-only references and exception-safe scratch state for local pose BA."""
from contextlib import contextmanager

import torch


def past_references(timestamps, current_frame):
    if len(timestamps) < 2 or not bool((timestamps[1:] > timestamps[:-1]).all()):
        raise ValueError('causal tracking requires two ordered past keyframes')
    if float(timestamps[-1]) >= current_frame:
        raise ValueError('causal local references must precede the current frame')
    return len(timestamps)-2, len(timestamps)-1


@contextmanager
def temporary_video_slot(video, source_indices=()):
    """Restore the next keyframe's initialization slot, including on failure."""
    with video.get_lock():
        index = video.counter.value
        capacity = len(video.poses)
        if index >= capacity:
            raise ValueError('causal tracking needs one free video scratch slot')
        saved = {name: value[index].clone() for name, value in vars(video).items()
                 if torch.is_tensor(value) and value.ndim and value.shape[0] == capacity
                 and name != 'affine_weights'}
        source_disps = video.disps[list(source_indices)].clone() if source_indices else None
    try:
        yield index
    finally:
        with torch.no_grad(), video.get_lock():
            for name, value in saved.items():
                getattr(video, name)[index] = value
            if source_disps is not None:
                video.disps[list(source_indices)] = source_disps
            video.counter.value = index
