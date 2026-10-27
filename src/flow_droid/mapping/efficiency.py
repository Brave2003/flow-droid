"""Bounded caches and sampled objectives for opt-in online backend experiments."""
from collections import Counter, OrderedDict
from contextlib import contextmanager
import time

import torch

from .u2d_geometry import project, sample


class TensorLRU:
    def __init__(self, max_bytes):
        self.max_bytes=int(max_bytes)
        self.bytes=0
        self.values=OrderedDict()
        self.hits=self.misses=0

    def get(self, key):
        if key not in self.values:
            self.misses+=1
            return None
        self.hits+=1
        self.values.move_to_end(key)
        return self.values[key]

    def put(self, key, values):
        size=sum(v.numel()*v.element_size() for v in values)
        if size>self.max_bytes:
            return
        if key in self.values:
            old=self.values.pop(key)
            self.bytes-=sum(v.numel()*v.element_size() for v in old)
        while self.bytes+size>self.max_bytes:
            _,old=self.values.popitem(last=False)
            self.bytes-=sum(v.numel()*v.element_size() for v in old)
        self.values[key]=values
        self.bytes+=size


def rotating_views(views, iteration, limit):
    if limit<=0 or len(views)<=limit:
        return list(views)
    if limit==1:
        return [views[iteration%len(views)]]
    history=views[1:]
    start=(iteration*(limit-1))%len(history)
    return [views[0]]+[history[(start+j)%len(history)] for j in range(limit-1)]


def budget_exhausted(elapsed, completed, total, seconds, minimum, *, require_dense=False, dense_completed=True):
    return (seconds>0 and elapsed>=seconds and completed>=min(total,max(minimum,total//2+2))
            and (not require_dense or dense_completed))


class ContributionFilter:
    """Center-error proxy, not FastGS's footprint score; unknown points survive."""
    def __init__(self):
        self.key=None
        self.views=OrderedDict()

    def update(self, key, frame, errors):
        if key!=self.key:
            self.views.clear();self.key=key
        self.views[frame]=errors.detach()
        self.views.move_to_end(frame)
        while len(self.views)>8:self.views.popitem(last=False)

    def keep(self):
        errors=torch.stack(list(self.views.values()))
        observed=torch.isfinite(errors).sum(0)
        return (observed<2)|((errors>.03).sum(0)>=2)


def sparse_projection_loss(source, target, source_camera, target_camera, source_depth,
                           target_depth, forward, backward, candidate):
    """Fixed observed matches, measured-depth/FB validity, normalized pixel loss."""
    with torch.no_grad():
        uv,z=project(source.detach(),source_camera)
        flow=sample(forward,uv)
        matched=uv+flow
        reverse=sample(backward,matched)
        sd=sample(source_depth,uv)[:,0]
        td=sample(target_depth,matched)[:,0]
        _,tz=project(target.detach(),target_camera)
        h,w=source_depth.shape
        valid=(torch.isfinite(uv).all(-1)&torch.isfinite(flow).all(-1)
               &torch.isfinite(reverse).all(-1)&torch.isfinite(td)&torch.isfinite(sd)
               &torch.isfinite(target).all(-1)&(sd>.01)&(td>.01)&(z>0)&(tz>0))
        for coordinates in (uv,matched):
            valid&=((coordinates[:,0]>=0)&(coordinates[:,0]<w-1)
                    &(coordinates[:,1]>=0)&(coordinates[:,1]<h-1))
        valid&=((z-sd).abs()<.05+.02*sd)&((tz-td).abs()<.05+.02*td)
        valid&=(flow+reverse).norm(dim=-1)<1.5
        valid&=sample(candidate.float(),uv)[:,0]>.5
    if not bool(valid.any()):
        return torch.nan_to_num(target).sum()*0.,0
    predicted,_=project(target[valid],target_camera)
    scale=predicted.new_tensor([2./w,2./h])
    return ((predicted-matched[valid])*scale).abs().mean(),int(valid.sum())


class WorkStats:
    """Optional phase CUDA events; synchronize only when a node finishes."""
    def __init__(self, device):
        self.device=device
        self.counts=Counter()
        self.phases=[]

    @contextmanager
    def phase(self, name):
        before,after=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        started=time.perf_counter();before.record()
        try:
            yield
        finally:
            after.record();self.phases.append((name,before,after,time.perf_counter()-started))

    def finish(self):
        torch.cuda.synchronize(self.device)
        result={'counts':dict(self.counts),'phases':[
            dict(name=n,cuda_ms=a.elapsed_time(b),host_seconds=s) for n,a,b,s in self.phases]}
        self.counts.clear();self.phases.clear()
        return result
