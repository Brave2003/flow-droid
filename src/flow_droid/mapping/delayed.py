"""Owned DROID snapshots for delayed map observations; never track into live video."""
import copy
from dataclasses import dataclass
from multiprocessing import Value

import torch


@dataclass
class MappingSnapshot:
    video: object
    indices: list
    timestamps: torch.Tensor
    poses: torch.Tensor
    uncertainties: torch.Tensor
    available_frame: int


def capture_snapshot(source, indices, available_frame, device):
    """Call only while the tracker is synchronized and waiting for its ACK."""
    device=torch.device(device)
    with source.get_lock():
        count=source.counter.value
        indices=list(indices)
        times=source.timestamp[:count].detach().cpu().clone()
        if (not indices or indices!=sorted(set(indices)) or indices[0]<0
                or indices[-1]>=count or float(times.max())>available_frame
                or not bool((times[1:]>times[:-1]).all())):
            raise ValueError('snapshot references must be ordered and already observed')
        local=copy.copy(source)
        local._mapping_snapshot=True
        local.cfg=copy.deepcopy(source.cfg)
        local.cfg['device']=str(device)
        local.cfg.setdefault('tracking',{})['buffer']=len(indices)+1
        local.device=str(device)
        local.counter=Value('i',len(indices))
        capacity=len(source.poses)
        for name,value in vars(source).items():
            if not torch.is_tensor(value):continue
            target=device if value.is_cuda else value.device
            if value.ndim and value.shape[0]==capacity and name!='affine_weights':
                selected=value[indices].detach().to(target,copy=True)
                owned=torch.cat((selected,torch.zeros_like(selected[:1])),0)
            else:
                owned=value.detach().to(target,copy=True)
            setattr(local,name,owned)
        poses=source.poses[:count].detach().to(device,copy=True)
        uncertainty=source.uncertainties[:count].detach().to(device,copy=True)
        if device.type=='cuda':torch.cuda.synchronize(device)
    return MappingSnapshot(local,indices,times,poses,uncertainty,int(available_frame))


def ready_keyframes(pending, init_end, initialized, end):
    pending=list(pending);ready=[]
    if not initialized and init_end is not None and (end or len(pending)>=5):
        ready.extend(range(init_end+1));initialized=True
    if end:
        ready.extend(pending);pending=[]
    elif initialized and len(pending)>5:
        ready.append(pending.pop(0))
    return ready,pending,initialized


def revised_observation_pose(base_c2w, original_left, original_right, left, right, weight):
    from lietorch import SE3
    a=SE3(left).inv()*SE3(original_left)
    b=SE3(right).inv()*SE3(original_right)
    correction=a*SE3.exp(weight*(a.inv()*b).log())
    return correction.matrix()@base_c2w
