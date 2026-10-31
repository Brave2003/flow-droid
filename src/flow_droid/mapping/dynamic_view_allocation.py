"""Causal, fixed-view-budget scheduling from detached flow evidence."""
import math

import torch
import torch.nn.functional as F


def _continuous_depth(depth):
    valid = torch.isfinite(depth) & (depth > 0)
    result = torch.zeros_like(valid)
    center = depth[1:-1, 1:-1]
    tolerance = .03 + .03 * center
    inner = valid[1:-1, 1:-1]
    for neighbor, is_valid in ((depth[:-2, 1:-1], valid[:-2, 1:-1]),
                               (depth[2:, 1:-1], valid[2:, 1:-1]),
                               (depth[1:-1, :-2], valid[1:-1, :-2]),
                               (depth[1:-1, 2:], valid[1:-1, 2:])):
        inner = inner & is_valid & ((neighbor-center).abs() < tolerance)
    result[1:-1, 1:-1] = inner
    return result


@torch.no_grad()
def direction_stats(predicted, observed, reverse, source_depth, target_depth, dynamic):
    """Return clipped pixel-residual sum, reliable count and dynamic-valid count.

    Flow inputs are HxWx2 in the backend convention 2*pixel/[W,H].
    Source/target depths and the dynamic proxy share this raster resolution.
    Returned scalar tensors stay on-device, with no host synchronization.
    """
    h, w = source_depth.shape
    if (target_depth.shape != (h, w) or dynamic.shape != (h, w) or
        predicted.shape != (h, w, 2) or observed.shape != predicted.shape or reverse.shape != predicted.shape):
        raise ValueError('flow, masks, and depth must have matching shapes')
    scale = observed.new_tensor([w/2., h/2.])
    obs_px, reverse_px, predicted_px = observed.detach()*scale, reverse.detach()*scale, predicted.detach()*scale
    source_valid = torch.isfinite(source_depth) & (source_depth > 0)
    source_support = dynamic.bool() & source_valid
    yy, xx = torch.meshgrid(torch.arange(h, device=observed.device, dtype=observed.dtype),
                            torch.arange(w, device=observed.device, dtype=observed.dtype), indexing='ij')
    x = xx + obs_px[..., 0]
    y = yy + obs_px[..., 1]
    inside = (torch.isfinite(obs_px).all(-1) & (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1))
    x = torch.nan_to_num(x, nan=-100., posinf=-100., neginf=-100.)
    y = torch.nan_to_num(y, nan=-100., posinf=-100., neginf=-100.)
    grid = torch.stack((2*x/max(w-1, 1)-1, 2*y/max(h-1, 1)-1), -1)[None]
    warped_reverse = F.grid_sample(reverse_px.permute(2, 0, 1)[None], grid,
                                   mode='bilinear', padding_mode='zeros', align_corners=True)[0].permute(1, 2, 0)
    target_continuous = F.grid_sample(_continuous_depth(target_depth)[None, None].to(observed.dtype), grid,
                                      mode='nearest', padding_mode='zeros', align_corners=True)[0, 0] > .5
    fb_error = torch.linalg.vector_norm(obs_px + warped_reverse, dim=-1)
    residual = torch.linalg.vector_norm(predicted_px-obs_px, dim=-1)
    reliable = (source_support & _continuous_depth(source_depth) & inside & target_continuous &
                torch.isfinite(warped_reverse).all(-1) & torch.isfinite(residual) &
                torch.isfinite(fb_error) & (fb_error <= 1.5))
    total = torch.where(reliable, torch.nan_to_num(residual).clamp(max=20.), 0.).sum()
    return total, reliable.sum(), source_support.sum()


def pair_score(forward, backward):
    """Equal directional means, or NaN unless both pass 64-pixel/10% support."""
    results = []
    for total, count, population in (forward, backward):
        supported = (count >= 64) & (count*10 >= population) & (population > 0)
        value = total / count.clamp_min(1)
        results.append(torch.where(supported, value, torch.full_like(value, float('nan'))))
    return (results[0]+results[1])/2


def select_views(baseline, available, scores, has_previous, cached):
    """Replace at most one scored non-newest baseline view, or leave it alone."""
    baseline = list(baseline)
    if len(baseline) < 3 or len(set(baseline)) != len(baseline):
        return baseline
    known = lambda uid: uid in scores and math.isfinite(scores[uid])
    donors = [uid for uid in baseline[1:] if uid in has_previous and known(uid)]
    if not donors:
        return baseline
    donor = min(donors, key=lambda uid: (scores[uid], uid))
    candidates = [uid for uid in available if uid not in baseline and uid in cached and
                  uid in has_previous and known(uid) and
                  has_previous[uid] == has_previous[donor]]
    if not candidates:
        return baseline
    candidate = min(candidates, key=lambda uid: (-scores[uid], uid))
    if scores[candidate] <= scores[donor]:
        return baseline
    baseline[baseline.index(donor)] = candidate
    return baseline


class CausalPriority:
    """Per-node score state: collect in iterations 25–33, freeze once at 34."""
    def __init__(self):
        self.observations = {}
        self.scores = None

    def observe(self, iteration, uid, score):
        if 25 <= iteration <= 33 and self.scores is None:
            self.observations.setdefault(uid, []).append(score.detach())

    def freeze(self):
        if self.scores is not None:
            return
        uids = sorted(self.observations)
        if not uids:
            self.scores = {}
            return
        means = []
        for uid in uids:
            values = torch.stack(self.observations[uid])
            finite = values[torch.isfinite(values)]
            means.append(finite.mean() if finite.numel() else values.new_tensor(float('nan')))
        means = torch.stack(means)
        self.scores = dict(zip(uids, means.detach().cpu().tolist()))
        self.observations.clear()

    def select(self, iteration, baseline, available, has_previous, cached):
        if not 34 <= iteration <= 49:
            return list(baseline)
        self.freeze()
        return select_views(baseline, available, self.scores, has_previous, cached)


def choose_window_indices(priority, iteration, window, baseline_indices, predecessors, flow_cache):
    """Adapt existing window indices without changing its ordering or RNG."""
    if priority is None or not 34 <= iteration <= 49:
        return list(baseline_indices)
    baseline = [window[i] for i in baseline_indices]
    has_previous = {uid: predecessors.get(uid) is not None for uid in window}
    cached = {uid for uid in window if (uid, predecessors.get(uid)) in flow_cache}
    selected = priority.select(iteration, baseline, window, has_previous, cached)
    index = {uid: i for i, uid in enumerate(window)}
    return [index[uid] for uid in selected]

