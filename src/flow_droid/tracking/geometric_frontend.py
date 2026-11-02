"""Lazy, measured-depth geometry for optional tracker initialization and BA weights."""
from collections import OrderedDict
import os
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .rigid_geometry import estimate_rigid_transform, geometry_evidence


class GeometryFrontend:
    def __init__(self, video, options, *, estimator=None):
        self.video=video;self.options=dict(options);self.estimator=estimator;self.cache=OrderedDict();self.events=[]
        self.enabled=any(bool(self.options.get(k,False)) for k in ('bootstrap','ba_weights','information_keyframes','flow_init'))
        self.conflict_factor=.25;self.cache_limit=512
        self.cache_hits=0;self.cache_misses=0;self.raft_forward_count=0

    def _flow(self):
        if self.estimator is None:
            from ..mapping.u2d_flow import FlowEstimator
            device=getattr(self.video,'device','cuda:0')
            self.estimator=FlowEstimator(self.options.get('raft_weights','pretrained/raft-things.pth'),device,scale=1.,iterations=20)
        return self.estimator

    def pair_evidence(self,image_a,image_b,depth_a,depth_b,intrinsics_full,key=None):
        if key is not None and tuple(key) in self.cache:
            self.cache_hits+=1;self.cache.move_to_end(tuple(key));return self.cache[tuple(key)]
        self.cache_misses+=1
        h,w=image_a.shape[-2:];blank=torch.zeros((h,w),dtype=torch.bool)
        result={'transform':None,'static_reliability':blank,'conflict':blank.clone(),'support':blank.clone(),'rigid_flow':None,'summary':{'status':'unknown_missing_sensor_depth'}}
        if depth_a is not None and depth_b is not None and self.enabled:
            da=torch.as_tensor(depth_a);db=torch.as_tensor(depth_b)
            if da.shape!=(h,w) or db.shape!=(h,w):raise ValueError('sensor depth must match RGB image shape')
            if bool(torch.isfinite(da).logical_and(da>.01).any()) and bool(torch.isfinite(db).logical_and(db>.01).any()):
                flow=self._flow();self.raft_forward_count+=1;ab=flow(image_a,image_b);self.raft_forward_count+=1;ba=flow(image_b,image_a)
                fit=estimate_rigid_transform(da,db,ab,ba,intrinsics_full);result.update(transform=fit['transform'],summary=fit['summary'])
                if fit['transform'] is not None:result.update(geometry_evidence(da,db,ab,ba,intrinsics_full,fit['transform']))
        # Missing input may arrive later; never cache that temporary unknown.
        if key is not None and depth_a is not None and depth_b is not None:
            self.cache[tuple(key)]=result
            while len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        return result

    def _pair_indices(self,i,j):
        video=self.video;ta=int(video.timestamp[i].item());tb=int(video.timestamp[j].item());depths=getattr(video,'localization_sensor_depths',{})
        intrinsics=video.intrinsics[i].detach().cpu()*float(video.down_scale)
        return self.pair_evidence(video.images[i],video.images[j],depths.get(ta),depths.get(tb),intrinsics,key=(ta,tb))

    def bootstrap(self,end_index):
        """Initialize W2C poses over half-open [0,end_index); never move anchor 0."""
        if not self.options.get('bootstrap',False):return {'enabled':False,'updated':0}
        count=int(end_index);updated=0;failed=0
        if count<1:return {'enabled':True,'updated':0,'failed':0}
        # Stage the complete chain so one missing pair cannot leave a pose jump.
        staged=self.video.poses[:count].detach().clone()
        for j in range(1,count):
            evidence=self._pair_indices(j-1,j);relative=evidence['transform'];record={'method':'bootstrap','source_timestamp':int(self.video.timestamp[j-1].item()),'target_timestamp':int(self.video.timestamp[j].item()),**evidence['summary']}
            if relative is None:
                failed+=1;self.events.append(record);break
            p=staged[j-1].detach().cpu().numpy();previous=np.eye(4);previous[:3,:3]=Rotation.from_quat(p[3:7]).as_matrix();previous[:3,3]=p[:3];current=relative@previous;out=np.r_[current[:3,3],Rotation.from_matrix(current[:3,:3]).as_quat()];staged[j]=torch.as_tensor(out,device=staged.device,dtype=staged.dtype);updated+=1;self.events.append(record)
        if failed:
            self.events.append({'method':'bootstrap','status':'atomic_fallback','proposed_updates':updated})
            return {'enabled':True,'updated':0,'failed':failed,'fallback':'atomic_rollback'}
        self.video.poses[1:count]=staged[1:count]
        return {'enabled':True,'updated':updated,'failed':0}

    def calibrate_weights(self,target,weight,ii,jj):
        """Only reliable contradiction reduces BA weight; unsupported stays unchanged."""
        if not self.options.get('ba_weights',False):return weight
        if weight.ndim!=5 or weight.shape[0]!=1 or weight.shape[-1]!=2 or weight.shape[1]!=len(ii) or len(ii)!=len(jj):raise ValueError('expected BA weights [1,E,h,w,2]')
        calibrated=weight.clone()
        for e,(a,b) in enumerate(zip(ii.tolist(),jj.tolist())):
            ev=self._pair_indices(int(a),int(b));mask=ev['conflict'][self.video.slice_h,self.video.slice_w].to(device=weight.device)
            if tuple(mask.shape)!=tuple(weight.shape[2:4]):raise ValueError('geometry sampling does not match BA grid')
            calibrated[0,e]=torch.where(mask[...,None],weight[0,e]*self.conflict_factor,weight[0,e]);self.events.append({'method':'ba_weights','source_timestamp':int(self.video.timestamp[a].item()),'target_timestamp':int(self.video.timestamp[b].item()),'conflict_cells':int(mask.sum()),'cache_helper':f'{os.getpid()}:{id(self)}','cache_hits':self.cache_hits,'cache_misses':self.cache_misses,'raft_forward_count':self.raft_forward_count,**ev['summary']})
        return calibrated


def get_geometry_frontend(video,cfg):
    """Reuse a helper within one tracking process without constructing RAFT at import."""
    options=cfg.get('tracking',{}).get('localization_experiments',{})
    helper=getattr(video,'_localization_geometry_frontend',None)
    if getattr(video, '_mapping_snapshot', False):
        # Re-evaluate the actual timestamp set when the snapshot gains a scratch
        # frame. Values stay read-only; the dictionary itself is snapshot-owned.
        known=getattr(video,'_localization_sensor_source',None)
        if known is None:
            known=getattr(video,'localization_sensor_depths',{})
            video._localization_sensor_source=known
        timestamps=[int(t) for t in video.timestamp[:video.counter.value].detach().cpu().tolist()]
        video.localization_sensor_depths={t:known[t] for t in timestamps if t in known}
    if helper is None or helper.video is not video:
        helper=GeometryFrontend(video,options);video._localization_geometry_frontend=helper
    return helper
