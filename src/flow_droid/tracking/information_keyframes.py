"""Optional static-motion candidate selection and bounded edge reranking."""
import math

import torch


def grid_coverage(mask, cells=4):
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.ndim != 2 or not mask.numel():
        return 0.
    occupied = 0
    for row in torch.tensor_split(mask, cells, dim=0):
        for cell in torch.tensor_split(row, cells, dim=1):
            if cell.numel() and int(cell.sum()) >= max(2, cell.numel() // 32):
                occupied += 1
    return occupied / float(cells * cells)


def static_motion_information(evidence, down_scale=8.):
    if evidence is None or evidence.get('transform') is None:
        return None
    support = torch.as_tensor(evidence['support'], dtype=torch.bool)
    conflict = torch.as_tensor(evidence['conflict'], device=support.device,
                               dtype=torch.bool)
    reliable = torch.as_tensor(evidence['static_reliability'], device=support.device)
    mask = support & ~conflict & (reliable > .5)
    flow = evidence.get('rigid_flow')
    if flow is None or tuple(flow.shape) != (2, *mask.shape):
        return None
    flow = torch.as_tensor(flow, device=mask.device)
    mask &= torch.isfinite(flow).all(dim=0)
    count = int(mask.sum())
    coverage = grid_coverage(mask)
    if count < 128 or coverage < .375:
        return None
    magnitude = flow[:, mask].float().norm(dim=0) / float(down_scale)
    motion = float(torch.quantile(magnitude, .6))
    if not math.isfinite(motion):
        return None
    return {'motion': motion, 'support_pixels': count, 'coverage': coverage,
            'static_fraction': float(mask.float().mean())}


def keyframe_decision(legacy_motion, threshold, evidence, *, forced=False,
                      down_scale=8.):
    information = static_motion_information(evidence, down_scale)
    if forced:
        source, keep = 'forced', True
    elif information is None:
        source, keep = 'legacy_fallback', float(legacy_motion) > float(threshold)
    else:
        source = 'static_geometry'
        keep = information['motion'] > float(threshold)
    record = dict(information or {}, source=source, keep=bool(keep),
                  legacy_motion=float(legacy_motion), threshold=float(threshold))
    return bool(keep), record


def edge_information_scores(distance, source_timestamps, target_timestamps, masks):
    """Rerank existing candidates; forced temporal edges stay with the caller.

    Unknown frame evidence has quality1, so original ranking is preserved when
    nothing is known. Known limited coverage gets a bounded penalty, never inf.
    The caller still uses the original distance threshold and edge-count budget.
    """
    scores = distance.clone()
    qualities = {}
    timestamps = set(int(t) for t in source_timestamps.tolist())
    timestamps.update(int(t) for t in target_timestamps.tolist())
    for timestamp in timestamps:
        mask = masks.get(timestamp)
        if mask is None:
            qualities[timestamp] = 1.
            continue
        mask = torch.as_tensor(mask, dtype=torch.bool)
        fraction = float(mask.float().mean()) if mask.numel() else 0.
        qualities[timestamp] = .5 + .5 * math.sqrt(fraction * grid_coverage(mask))
    penalties = [min(qualities[int(a)], qualities[int(b)])
                 for a, b in zip(source_timestamps.tolist(), target_timestamps.tolist())]
    return scores / scores.new_tensor(penalties)
