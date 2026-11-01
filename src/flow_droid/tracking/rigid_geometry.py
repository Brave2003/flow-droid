"""Measured RGB-D and bidirectional flow geometry; transforms are source-to-target."""
import cv2
import numpy as np
import torch


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _inputs(depth_a, depth_b, flow_ab, flow_ba, intrinsics):
    a,b = _numpy(depth_a).astype(np.float32),_numpy(depth_b).astype(np.float32)
    f,g = _numpy(flow_ab).astype(np.float32),_numpy(flow_ba).astype(np.float32)
    k=_numpy(intrinsics).astype(np.float64).reshape(-1)
    if a.ndim!=2 or b.shape!=a.shape or f.shape!=(2,*a.shape) or g.shape!=f.shape or k.size!=4 or not np.isfinite(k).all() or min(k[:2])<=0:
        raise ValueError('expected matching depths, 2xHxW flows and fx,fy,cx,cy')
    return a,b,f,g,k


def _correspondences(a,b,f,g):
    h,w=a.shape;y,x=np.mgrid[:h,:w].astype(np.float32); u=x+f[0];v=y+f[1]
    inside=np.isfinite(u)&np.isfinite(v)&(u>=1)&(u<w-2)&(v>=1)&(v<h-2)
    safe_u=np.where(inside,u,0).astype(np.float32);safe_v=np.where(inside,v,0).astype(np.float32)
    rb=np.stack([cv2.remap(g[i],safe_u,safe_v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan) for i in range(2)])
    target=cv2.remap(b,safe_u,safe_v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    valid_b=np.isfinite(b)&(b>.01);clean=np.where(valid_b,b,0);lo=cv2.erode(np.where(valid_b,b,1e6),np.ones((3,3),np.uint8));hi=cv2.dilate(clean,np.ones((3,3),np.uint8));good=cv2.erode(valid_b.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&((hi-lo)<=.1)
    b_good=cv2.remap(good.astype(np.uint8),safe_u,safe_v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    valid_a=np.isfinite(a)&(a>.01);safe_a=np.where(valid_a,a,0);amin=cv2.erode(np.where(valid_a,a,1e6),np.ones((3,3),np.uint8));amax=cv2.dilate(safe_a,np.ones((3,3),np.uint8));a_good=cv2.erode(valid_a.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&((amax-amin)<=.1)
    support=inside&a_good&b_good&np.isfinite(f).all(axis=0)&np.isfinite(rb).all(axis=0)&(np.linalg.norm(f+rb,axis=0)<=1.5)
    return x,y,u,v,target,support


def _world(x,y,z,k):
    fx,fy,cx,cy=k
    return np.stack(((x-cx)*z/fx,(y-cy)*z/fy,z),axis=-1)


def estimate_rigid_transform(depth_a,depth_b,flow_ab,flow_ba,intrinsics):
    """3-D rigid RANSAC with real sensor depth, FB validity and spatial support gates."""
    a,b,f,g,k=_inputs(depth_a,depth_b,flow_ab,flow_ba,intrinsics);h,w=a.shape
    x,y,u,v,z2,support=_correspondences(a,b,f,g); sample=np.zeros_like(support);sample[::4,::4]=True;valid=support&sample
    pts=_world(x,y,a,k)[valid].astype(np.float64); target=_world(u,v,z2,k)[valid].astype(np.float64);pixels=np.stack((u,v),axis=-1)[valid].astype(np.float64)
    # Fixed uniform raster subsampling bounds RANSAC cost on full-resolution input.
    step=max(1, int(np.ceil(len(pts)/2048)))
    pts,target,pixels=pts[::step],target[::step],pixels[::step]
    result={'transform':None,'summary':{'correspondences':int(valid.sum()),'inliers':0,'occupied_cells':0,'status':'insufficient_support'}}
    if len(pts)<40:return result
    def fit(src,dst):
        sc=src.mean(0);dc=dst.mean(0);U,S,V=np.linalg.svd((src-sc).T@(dst-dc));fix=np.eye(3);fix[2,2]=np.linalg.det(V.T@U.T);R=V.T@fix@U.T;return R,dc-R@sc
    rng=np.random.default_rng(43); best=np.zeros(len(pts),bool)
    for _ in range(150):
        ids=rng.choice(len(pts),3,replace=False);sampled=pts[ids]
        if np.linalg.norm(np.cross(sampled[1]-sampled[0],sampled[2]-sampled[0]))<1e-6:continue
        R,t=fit(sampled,target[ids]);mask=np.linalg.norm(pts@R.T+t-target,axis=1)<.05
        if mask.sum()>best.sum():best=mask
    ii=np.flatnonzero(best);cells=set(zip(np.clip((pixels[ii,0]*4/w).astype(int),0,3),np.clip((pixels[ii,1]*4/h).astype(int),0,3)));result['summary'].update(inliers=len(ii),occupied_cells=len(cells))
    if len(ii)<30 or len(ii)/len(pts)<.4 or len(cells)<6:return result
    R,t=fit(pts[ii],target[ii]);T=np.eye(4);T[:3,:3]=R;T[:3,3]=t
    if not np.isfinite(T).all():return result
    result['transform']=T;result['summary'].update(status='accepted',metric_inliers=len(ii),inlier_fraction=float(len(ii)/len(pts)))
    return result


def geometry_evidence(depth_a,depth_b,flow_ab,flow_ba,intrinsics,transform):
    """Classify direct flow correspondence; unknown is neither static nor conflict."""
    a,b,f,g,k=_inputs(depth_a,depth_b,flow_ab,flow_ba,intrinsics); x,y,u,v,z2,base=_correspondences(a,b,f,g);T=np.asarray(transform,dtype=np.float64)
    if T.shape!=(4,4) or not np.isfinite(T).all():raise ValueError('invalid transform')
    xyz=_world(x,y,a,k);q=xyz@T[:3,:3].T+T[:3,3];z=q[...,2];safe=np.where(z>1e-6,z,1);ur=k[0]*q[...,0]/safe+k[2];vr=k[1]*q[...,1]/safe+k[3];rigid=np.stack((ur-x,vr-y)).astype(np.float32);error=np.sqrt((u-ur)**2+(v-vr)**2);visible=base&np.isfinite(z)&(z>.01)&(z2>=z-.08);static=visible&(error<=1.5)&(np.abs(z2-z)<=.08);conflict=visible&(error>=3.)
    return {'static_reliability':torch.from_numpy(static),'conflict':torch.from_numpy(conflict),'support':torch.from_numpy(static | conflict),'rigid_flow':torch.from_numpy(rigid)}
