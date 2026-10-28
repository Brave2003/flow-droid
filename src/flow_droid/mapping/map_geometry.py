"""Sampled RGB-D surfaces, insertion filtering and cached local rigidity."""
import math

import torch

from .u2d_geometry import project, unproject, tcw
from .efficiency import TensorLRU


def pixel_scales(depth, focal, downsample):
    std=(depth/(float(focal))*max(1.,float(downsample))**.5*.5).clamp_min(1e-4)
    return std.log()[:,None].expand(-1,3).contiguous()


@torch.no_grad()
def depth_surface(depth, camera):
    h,w=depth.shape
    y,x=torch.meshgrid(torch.arange(h,device=depth.device),torch.arange(w,device=depth.device),indexing='ij')
    points=unproject(torch.stack((x,y),-1).float().reshape(-1,2),depth.reshape(-1),camera).reshape(h,w,3)
    normal=torch.zeros_like(points)
    normal[1:-1,1:-1]=torch.cross(points[1:-1,2:]-points[1:-1,:-2],
                                 points[2:,1:-1]-points[:-2,1:-1],dim=-1)
    norm=normal.norm(dim=-1)
    valid=torch.isfinite(depth)&(depth>.01)&(norm>1e-8)
    for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        neighbor=torch.roll(depth,(dy,dx),(0,1))
        valid&=torch.isfinite(neighbor)&(neighbor>.01)&((neighbor-depth).abs()<.03+.03*depth)
    valid[[0,-1]]=False;valid[:,[0,-1]]=False
    normal=normal/norm.clamp_min(1e-8)[...,None]
    return points,normal,valid


def validate_surface_thickness(value):
    ratio = float(value)
    if not math.isfinite(ratio) or not .125 <= ratio <= 1.:
        raise ValueError('surface_thickness_ratio must be finite and between .125 and 1')
    return ratio


@torch.no_grad()
def surface_birth_parameters(points, scales, rotations, dynamic, camera, *, thickness_ratio=.25):
    """Orient reliable static births using measured depth; preserve all fallback rows.

    Scales are log standard deviations and quaternions are world-space wxyz.
    Tangent scales retain the source spherical NN estimate; only thickness shrinks.
    No normals from motion-filled depth or dynamic temporal rotations are used.
    """
    ratio = validate_surface_thickness(thickness_ratio)
    count = len(points)
    if (points.shape != (count,3) or scales.shape != (count,3)
            or rotations.shape != (count,4) or dynamic.shape != (count,)):
        raise ValueError('surface birth requires aligned Nx3/Nx3/Nx4/N parameters')
    applied = torch.zeros(count,dtype=torch.bool,device=points.device)
    if not count or getattr(camera,'motion_mask',None) is None:
        return scales,rotations,applied
    depth = torch.as_tensor(camera.depth,device=points.device,dtype=points.dtype)
    mask = torch.as_tensor(camera.motion_mask,device=points.device,dtype=torch.bool)
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError('surface birth requires matching measured depth and static mask')
    h,w = depth.shape
    if min(h,w) < 3:
        return scales,rotations,applied
    _,normals,valid = depth_surface(depth,camera)
    # A static center alone cannot certify the normal stencil at a motion edge.
    valid &= mask
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        valid &= torch.roll(mask,(dy,dx),(0,1))
    uv,z = project(points,camera)
    finite = torch.isfinite(points).all(-1)&torch.isfinite(uv).all(-1)&torch.isfinite(z)
    pixels = torch.nan_to_num(uv,nan=-1.,posinf=-1.,neginf=-1.).round().long()
    x,y = pixels.unbind(-1)
    inside = finite&(z>.01)&(x>=0)&(x<w)&(y>=0)&(y<h)
    x,y = x.clamp(0,w-1),y.clamp(0,h-1)
    normal = normals[y,x]
    center = torch.linalg.inv(tcw(camera,points.device))[:3,3]
    ray = points-center
    facing = (normal*torch.nn.functional.normalize(ray,dim=-1)).sum(-1).abs()
    lower,upper = scales.amin(-1),scales.amax(-1)
    applied = (inside&~dynamic&valid[y,x]&((z-depth[y,x]).abs()<.03+.03*depth[y,x])
               &torch.isfinite(scales).all(-1)&torch.isfinite(rotations).all(-1)
               &(rotations.norm(dim=-1)>1e-8)&(lower>=math.log(1e-4))
               &(upper-lower<=1e-6)&(facing>=.25))
    # Shortest-arc rotation from local +z; handle the antiparallel normal explicitly.
    q = torch.stack((1+normal[:,2],-normal[:,1],normal[:,0],torch.zeros_like(z)),-1)
    opposite = q.norm(dim=-1)<1e-6
    q[opposite] = q.new_tensor([0.,1.,0.,0.])
    q = torch.nn.functional.normalize(q,dim=-1)
    thickness = (scales[:,:2].mean(-1)+math.log(ratio)).minimum(scales[:,2])
    thickness = thickness.maximum(upper-math.log(8.)).clamp_min(math.log(1e-4))
    new_scales,new_rotations = scales.clone(),rotations.clone()
    new_scales[applied,2] = thickness[applied]
    new_rotations[applied] = q[applied]
    return new_scales,new_rotations,applied


def plane_loss(points, camera, depth, surface, normals, valid):
    with torch.no_grad():
        uv,z=project(points.detach(),camera)
        uv=uv.round().long();h,w=depth.shape
        inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(z>0)
        uv[:,0].clamp_(0,w-1);uv[:,1].clamp_(0,h-1)
        x,y=uv.unbind(-1)
        support=inside&valid[y,x]&((z-depth[y,x]).abs()<.15)
        targets=surface[y,x];normal=normals[y,x]
    if not bool(support.any()):return points.sum()*0.
    return ((points[support]-targets[support])*normal[support]).sum(-1).abs().mean()


def edge_length_loss(points, edges, reference):
    if not len(edges):return points.sum()*0.
    lengths=(points[edges[:,0]]-points[edges[:,1]]).norm(dim=-1)
    return (lengths-reference).abs().mean()


@torch.no_grad()
def redundant_pixels(depth, accumulated, opacity, rgb, rendered):
    expected=accumulated/opacity.clamp_min(1e-6)
    return ((opacity>.9)&torch.isfinite(depth)&(depth>.01)
            &((expected-depth).abs()<.03+.01*depth)&((rgb-rendered).abs().mean(0)<.05))


class SparseGeometry:
    def __init__(self, backend):
        self.backend=backend
        self.cache=TensorLRU(64*1024**2)
        self.graph_key=None
        self.edges=None
        self.reference=None

    @torch.no_grad()
    def _graph(self):
        from scipy.spatial import cKDTree
        gs=self.backend.gaussians
        key=(gs._xyz.data_ptr(),len(gs.get_xyz),max(self.backend.viewpoints))
        if key==self.graph_key:return
        indices=torch.nonzero(gs.dygs,as_tuple=False)[:,0]
        dynamic=gs.get_xyz[indices].detach()+gs.get_delta_xyz(-1).detach()
        selected=torch.arange(0,len(dynamic),max(1,(len(dynamic)+2047)//2048),device=dynamic.device)[:2048]
        self.edges=torch.empty((0,2),device=dynamic.device,dtype=torch.long)
        if len(selected)>1:
            positions=dynamic[selected].cpu().numpy()
            distances,neighbors=cKDTree(positions).query(positions,k=min(5,len(selected)),distance_upper_bound=.2)
            rows=torch.arange(len(selected),device=dynamic.device)[:,None].expand_as(torch.as_tensor(neighbors,device=dynamic.device))
            neighbors=torch.as_tensor(neighbors,device=dynamic.device)
            keep=(neighbors<len(selected))&(rows<neighbors)
            edge=torch.stack((rows[keep],neighbors[keep]),-1)
            self.edges=selected[edge]
            colors=gs._features_dc[indices,0].detach()
            color_agreement=(colors[self.edges[:,0]]-colors[self.edges[:,1]]).norm(dim=-1)<1.
            self.edges=self.edges[color_agreement]
        self.reference=(dynamic[self.edges[:,0]]-dynamic[self.edges[:,1]]).norm(dim=-1)
        self.graph_key=key
        if self.backend.work_stats:self.backend.work_stats.counts['graph_rebuilds']+=1

    def loss(self, camera, offset):
        backend=self.backend;gs=backend.gaussians
        zero=gs._xyz.sum()*0.;loss=zero
        geometry=float(backend.options.get('plane_weight',0))
        if geometry:
            key=(camera.uid,getattr(camera,'geometry_version',0))
            cached=self.cache.get(key)
            if cached is None:
                depth=torch.from_numpy(camera.depth).to(backend.device)
                surface,normal,valid=depth_surface(depth,camera)
                cached=(depth,surface,normal,valid);self.cache.put(key,cached)
            eligible=torch.nonzero(gs.unique_kfIDs.to(backend.device)<=camera.uid,as_tuple=False)[:,0]
            indices=eligible[::max(1,(len(eligible)+1023)//1024)][:1024]
            movement=torch.zeros_like(gs.get_xyz);movement[gs.dygs]=offset
            loss+=geometry*plane_loss((gs.get_xyz+movement)[indices],camera,*cached)
        rigidity=float(backend.options.get('rigidity_weight',0))
        if rigidity and bool(gs.dygs.any()):
            self._graph()
            birth=gs.unique_kfIDs.to(backend.device)[gs.dygs]
            valid=(birth[self.edges[:,0]]<=camera.uid)&(birth[self.edges[:,1]]<=camera.uid)
            loss+=rigidity*edge_length_loss(gs.get_xyz[gs.dygs]+offset,self.edges[valid],self.reference[valid])
        return loss
