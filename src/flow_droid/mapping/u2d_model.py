"""Dynamic-only offsets and Fourier appearance; no static prune/reset rules.

Flow4D's per-keyframe displacement idea is retained. Unlike the discarded
all-scene mapper, static background never receives these motion parameters.
"""
import math
import torch
from torch import nn


def quat_multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


class DynamicCloud(nn.Module):
    def __init__(self, device='cuda', max_points=50000, fourier_k=4, time_scale=300.):
        super().__init__()
        if max_points < 1 or fourier_k < 0 or time_scale <= 0:
            raise ValueError('invalid dynamic capacity or Fourier time scale')
        self.device = torch.device(device)
        self.max_points, self.k, self.time_scale = max_points, fourier_k, time_scale
        self.register_buffer('reference', torch.empty(0, 3, device=self.device))
        self.register_buffer('birth', torch.empty(0, dtype=torch.long, device=self.device))
        self.register_buffer('anchors', torch.empty(0, dtype=torch.long, device=self.device))
        self.register_buffer('ids', torch.empty(0, dtype=torch.long, device=self.device))
        for name in ('grad_sum', 'grad_count', 'max_radii'):
            self.register_buffer(name, torch.empty(0, device=self.device))
        self.color = nn.Parameter(torch.empty(0, 3, device=self.device))
        self.scale = nn.Parameter(torch.empty(0, 3, device=self.device))
        self.rotation = nn.Parameter(torch.empty(0, 4, device=self.device))
        self.opacity = nn.Parameter(torch.empty(0, 1, device=self.device))
        self.fourier_opacity = nn.Parameter(torch.empty(0, 2*fourier_k, device=self.device))
        self.fourier_rotation = nn.Parameter(torch.empty(0, 2*fourier_k, 3, device=self.device))
        self.offsets = nn.ParameterDict()
        self.times = {}
        self.optimizer = None
        self.next_id = 0
        self.flow4d_rates = False

    def __len__(self):
        return len(self.reference)

    @classmethod
    def from_checkpoint(cls, payload, device='cuda'):
        import copy
        config = payload.get('model', {})
        if not config:
            source = payload.get('config', {})
            config = {'max_points': source.get('max_points', 50000),
                      'fourier_k': source.get('fourier_k', 4)}
        model = cls(device=device, **config)
        model.flow4d_rates = payload.get('flow4d_rates', False)
        for frame, timestamp in sorted(payload['times'].items()):
            model.begin_frame(int(frame), timestamp)
        state = payload['state']
        if len(state['reference']):
            model.append(state['reference'], state['color'].sigmoid(), state['scale'].exp(),
                         frame=min(model.times), anchor=0)
        model.load_state_dict(state)
        model.next_id = payload['next_id']
        if payload.get('optimizer') is not None:
            model.optimizer.load_state_dict(copy.deepcopy(payload['optimizer']))
        return model

    def _capture(self):
        if self.optimizer is None:
            return {}
        return {name: self.optimizer.state.get(parameter, {})
                for name, parameter in self.named_parameters()}

    def _optimizer(self, old):
        if not len(self):
            return
        rates = {'color': .0025, 'scale': .005, 'rotation': .001,
                 'opacity': .05, 'fourier_opacity': .001, 'fourier_rotation': .001}
        groups = [{'params': [p], 'name': name,
                   'lr': ((.0008 if name.startswith('offsets.') else rates[name])
                          if self.flow4d_rates else (.01 if name.startswith('offsets.') else .0025))}
                  for name, p in self.named_parameters() if p.numel()]
        self.optimizer = torch.optim.Adam(groups, eps=1e-15 if self.flow4d_rates else 1e-8)
        for name, parameter in self.named_parameters():
            if not parameter.numel():
                continue
            for key, value in old.get(name, {}).items():
                if torch.is_tensor(value) and value.ndim:
                    expanded = torch.zeros_like(parameter)
                    expanded[tuple(slice(0, s) for s in value.shape)] = value
                    self.optimizer.state[parameter][key] = expanded
                else:
                    self.optimizer.state[parameter][key] = value.clone() if torch.is_tensor(value) else value

    def begin_frame(self, frame, timestamp):
        frame = int(frame)
        if frame in self.times:
            return
        if self.times and frame <= max(self.times):
            raise ValueError('dynamic frames must be chronological')
        if len(self.times) >= 512:
            raise RuntimeError('dynamic timestamp budget exhausted (512)')
        old = self._capture()
        previous = self.offsets[str(max(self.times))].detach() if self.times else torch.zeros_like(self.reference)
        self.times[frame] = float(timestamp)
        self.offsets[str(frame)] = nn.Parameter(previous.clone())
        self._optimizer(old)

    def append(self, points, colors, scales, *, frame, anchor):
        count = min(len(points), self.max_points - len(self))
        if count <= 0:
            return 0
        if frame not in self.times:
            raise ValueError('begin_frame must precede birth')
        old = self._capture()
        points, colors, scales = [value[:count].detach().to(self.device).float()
                                  for value in (points, colors, scales)]
        if not torch.isfinite(points).all() or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError('birth geometry must be finite with positive scales')
        self.reference = torch.cat((self.reference, points))
        for name, value in [('birth', frame), ('anchors', anchor)]:
            setattr(self, name, torch.cat((getattr(self, name),
                    torch.full((count,), int(value), device=self.device, dtype=torch.long))))
        self.ids = torch.cat((self.ids, torch.arange(self.next_id, self.next_id+count, device=self.device)))
        self.next_id += count
        for name in ('grad_sum', 'grad_count', 'max_radii'):
            setattr(self, name, torch.cat((getattr(self, name), torch.zeros(count, device=self.device))))
        rotation = torch.zeros(count, 4, device=self.device)
        rotation[:, 0] = 1
        values = {'color': torch.logit(colors.clamp(.001, .999)),
                  'scale': scales.log(), 'rotation': rotation,
                  'opacity': torch.full((count, 1), math.log(9), device=self.device),
                  'fourier_opacity': torch.zeros(count, 2*self.k, device=self.device),
                  'fourier_rotation': torch.zeros(count, 2*self.k, 3, device=self.device)}
        for name, value in values.items():
            setattr(self, name, nn.Parameter(torch.cat((getattr(self, name).detach(), value))))
        for key in list(self.offsets):
            self.offsets[key] = nn.Parameter(torch.cat((self.offsets[key].detach(), torch.zeros(count, 3, device=self.device))))
        self._optimizer(old)
        return count

    @torch.no_grad()
    def accumulate(self, package, static_count):
        screen = package.get('viewspace_points')
        if screen is None or screen.grad is None:
            return
        radii = package['radii'][static_count:]
        visible = radii > 0
        self.max_radii[visible] = torch.maximum(self.max_radii[visible], radii[visible].float())
        self.grad_sum[visible] += screen.grad[static_count:][visible, :2].norm(dim=-1)
        self.grad_count[visible] += 1

    @torch.no_grad()
    def densify_and_prune(self, threshold, min_opacity, extent, max_screen_size, *, generator):
        """Flow4D clone/split rules; preserve every time column and Adam row.

        No visibility-count pruning or opacity reset: reference offset mode
        explicitly exempts dynamic Gaussians from nonvisible opacity reset.
        Returns new-row -> old-row mapping for observation support bookkeeping.
        """
        old = self._capture()
        gradient = self.grad_sum/self.grad_count.clamp_min(1)
        scales = self.scale.exp()
        prune = self.opacity.sigmoid()[:, 0] < min(.4, min_opacity)
        eligible = (gradient >= threshold) & ~prune
        small = scales.max(-1).values <= .01*extent
        clone = torch.where(eligible & small)[0]
        split = torch.where(eligible & ~small)[0]
        # Both cloning and a two-way split add one net row per selected parent.
        budget = max(0, self.max_points-int((~prune).sum()))
        clone = clone[:budget]
        split = split[:max(0, budget-len(clone))]
        keep = ~prune
        keep[split] = False
        kept = torch.where(keep)[0]
        children = torch.cat((clone, split.repeat(2)))
        rows = torch.cat((kept, children))
        split_child = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        split_child[len(kept)+len(clone):] = True
        new_scale = self.scale[rows].clone()
        new_scale[split_child] -= math.log(1.6)
        # Reference ordering matters: large high-gradient parents may split
        # into valid children. Prune the resulting geometry, not the parents.
        radii = self.max_radii[rows].clone()
        radii[len(kept):] = 0
        size_prune = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        if max_screen_size:
            size_prune = (radii > max_screen_size) | (new_scale.exp().max(-1).values > .1*extent)
        kept_count = int((~size_prune[:len(kept)]).sum())
        rows, split_child, new_scale = rows[~size_prune], split_child[~size_prune], new_scale[~size_prune]
        for name in ('reference', 'birth', 'anchors', 'ids'):
            setattr(self, name, getattr(self, name)[rows].clone())
        child_count = len(rows)-kept_count
        self.ids[kept_count:] = torch.arange(self.next_id, self.next_id+child_count, device=self.device)
        self.next_id += child_count
        for name, parameter in list(self.named_parameters()):
            value = nn.Parameter(parameter.detach()[rows].clone())
            if name.startswith('offsets.'):
                self.offsets[name.split('.')[1]] = value
            else:
                setattr(self, name, value)
        self.scale.copy_(new_scale)
        if bool(split_child.any()):
            # Rotate sampled local offsets into the reference Gaussian frame.
            noise = torch.randn(int(split_child.sum()), 3, generator=generator).to(self.device)*scales[rows[split_child]]
            q = torch.nn.functional.normalize(self.rotation[split_child], dim=-1)
            noise = noise+2*torch.cross(q[:, 1:], torch.cross(q[:, 1:], noise, dim=-1)+q[:, :1]*noise, dim=-1)
            self.reference[split_child] += noise
        selected_old = {}
        for name, state in old.items():
            selected_old[name] = {}
            for key, value in state.items():
                if torch.is_tensor(value) and value.ndim:
                    value = value[rows].clone()
                    value[kept_count:] = 0
                selected_old[name][key] = value
        self.optimizer = None
        self._optimizer(selected_old)
        for name in ('grad_sum', 'grad_count', 'max_radii'):
            setattr(self, name, torch.zeros(len(rows), device=self.device))
        return rows, {'cloned': len(clone), 'split': len(split),
                      'pruned': int(prune.sum())+int(size_prune.sum())}

    def state(self, frame, *, detach_offsets=False):
        key = max((key for key in self.times if key <= frame), default=min(self.times))
        offset = self.offsets[str(key)]
        if detach_offsets:
            offset = offset.detach()
        phase = torch.arange(1, self.k+1, device=self.device) * (2*math.pi * (self.times[key]-min(self.times.values()))/self.time_scale)
        basis = torch.cat((phase.cos(), phase.sin()))
        op_delta = (self.fourier_opacity*basis).sum(-1, keepdim=True)
        vector = (self.fourier_rotation*basis[None, :, None]).sum(1)
        angle = vector.norm(dim=-1, keepdim=True)
        delta_q = torch.cat(((angle*.5).cos(), .5*torch.sinc(angle/(2*math.pi))*vector), -1)
        rotation = quat_multiply(torch.nn.functional.normalize(self.rotation, dim=-1), delta_q)
        return {'xyz': self.reference + offset, 'color': self.color.sigmoid(),
                'scale': self.scale.exp().clamp(1e-5, 1.), 'rotation': rotation,
                'opacity': (self.opacity+op_delta).sigmoid()*(self.birth[:, None] <= frame)}

    @torch.no_grad()
    def revise_camera(self, frame, old_tcw, new_tcw, observed):
        """Correct this node's measured world positions, without double gauge shifts.

        Reference changes are compensated in every offset column first. Other
        observed nodes keep their world positions until their own camera is
        revised. A common camera gauge update therefore applies exactly once.
        """
        from scipy.spatial.transform import Rotation
        if str(frame) not in self.offsets:
            return
        delta = torch.linalg.inv(new_tcw.to(self.device)) @ old_tcw.to(self.device)
        r, t = delta[:3, :3], delta[:3, 3]
        mask = self.anchors == frame
        if bool(mask.any()):
            old_reference = self.reference[mask].clone()
            self.reference[mask] = old_reference @ r.T + t
            shift = old_reference-self.reference[mask]
            for offset in self.offsets.values():
                offset[mask] += shift
            xyzw = Rotation.from_matrix(r.cpu().numpy()).as_quat()
            q = torch.tensor(xyzw[[3, 0, 1, 2]], device=self.device, dtype=self.rotation.dtype)
            self.rotation[mask] = quat_multiply(q.expand_as(self.rotation[mask]), self.rotation[mask])
        supported = torch.zeros(len(self), device=self.device, dtype=torch.bool)
        supported[:len(observed)] = observed
        offset = self.offsets[str(frame)]
        xyz = self.reference[supported]+offset[supported]
        offset[supported] = xyz @ r.T+t-self.reference[supported]
        if self.optimizer is not None:
            for p, rows in ((self.rotation, mask), (offset, supported)):
                for key in ('exp_avg', 'exp_avg_sq'):
                    if key in self.optimizer.state.get(p, {}):
                        self.optimizer.state[p][key][rows] = 0
