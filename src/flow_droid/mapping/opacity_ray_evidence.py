"""Conservative observed free-space proxy for a 3-D ellipsoid along source rays."""
import torch


def reliable_background(depth, motion_mask, *, near, continuity):
    valid = torch.isfinite(depth) & (depth > near) & motion_mask.bool()
    reliable = valid.clone()
    for axis in (0, 1):
        a = [slice(None), slice(None)]; b = a.copy()
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a,b = tuple(a),tuple(b)
        edge = (~valid[a]) | (~valid[b]) | ((depth[a]-depth[b]).abs() > continuity)
        reliable[a] &= ~edge; reliable[b] &= ~edge
    return reliable


def ray_ellipsoid_front(rays, mean, covariance, measured_depth, *, margin=.05, near=.01):
    """True only if full 3-sigma ray intersection precedes the measured surface.

    Rays are camera coordinates parametrized by z. This geometry is a proxy, not
    a calibrated volumetric opacity model; actual visibility must be checked in
    the full original joint renderer independently.
    """
    rays, mean, covariance, measured_depth = (x.to(dtype=torch.float64) for x in (rays, mean, covariance, measured_depth))
    if not bool(torch.isfinite(covariance).all()) or not bool(torch.isfinite(mean).all()):
        return torch.zeros(rays.shape[:-1], device=rays.device, dtype=torch.bool)
    cholesky, info = torch.linalg.cholesky_ex(covariance)
    if bool(info != 0):
        return torch.zeros(rays.shape[:-1], device=rays.device, dtype=torch.bool)
    inverse = torch.cholesky_inverse(cholesky)
    q = torch.einsum('...i,ij,...j->...', rays, inverse, rays)
    dot = torch.einsum('...i,ij,j->...', rays, inverse, mean)
    center = dot / q
    minimum = mean @ inverse @ mean - dot.square() / q
    radius2 = 9. - minimum
    half = torch.sqrt(torch.clamp_min(radius2 / q, 0.))
    return (torch.isfinite(center) & torch.isfinite(half) & torch.isfinite(measured_depth)
            & (q > 0) & (radius2 >= 0) & (center - half > near)
            & (center + half + margin < measured_depth))


def confirm_views(candidates):
    """Require two distinct uid observations, with unknown as false."""
    if not candidates:
        return torch.zeros(0, dtype=torch.bool)
    return torch.stack(list(candidates.values())).sum(dim=0) >= 2


def _quaternion_rotation(q):
    q = q.double()
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-15)
    w,x,y,z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),dim=-1).reshape(-1,3,3)


def build_background_masks(backend, ids, *, near=.01, continuity=.1):
    """Prior U background + real-depth continuity + bidirectional rigid evidence.

    Each camera is checked against its preceding saved source camera. The first
    has no independent preceding view and is unknown. No novel pixels are used.
    """
    from .nonrigid_evidence import classify_nonrigid
    masks = {}
    for ix, uid in enumerate(ids):
        camera = backend.viewpoints[uid]
        depth = torch.as_tensor(camera.depth,device=backend.device)
        base = reliable_background(depth, camera.motion_mask, near=near, continuity=continuity)
        if ix == 0:
            masks[uid] = torch.zeros_like(base).cpu()
            continue
        previous = backend.viewpoints[ids[ix-1]]
        current_rgb = camera.original_image.to(backend.device)
        previous_rgb = previous.original_image.to(backend.device)
        with torch.no_grad():
            forward = backend.flow(previous_rgb,current_rgb)
            backward = backend.flow(current_rgb,previous_rgb)
            rigid = classify_nonrigid(depth, torch.as_tensor(previous.depth,device=backend.device),
                                      forward,backward,camera,previous)
            masks[uid] = (base & (rigid == 1)).cpu()
        if ix % 20 == 0:
            print('BACKGROUND', ix, '/', len(ids), flush=True)
    return masks


def prepare_ray_evidence(backend, visible, *, margin=.05, near=.01, continuity=.1,
                         min_visible=.01, min_free=.01):
    """Compute row-specific ray masks and genuine original-joint free weights.

    `visible` is a sealed 196xN full-image joint-contribution audit of the same
    checkpoint. A full-view weight below min_free cannot contribute min_free in a
    subset; culling below that threshold is conservative under the same alpha.
    """
    from .reference.renderer import render
    from .opacity_ray_tiles import prepare_tiles, ray_front_inverse
    gs=backend.gaussians; ids=list(gs.kf_list); device=backend.device
    if visible.shape != (len(ids), len(gs.get_xyz)) or min_visible < min_free or min_free <= 0:
        raise ValueError('invalid sealed joint visibility cache or thresholds')
    if not torch.isfinite(torch.as_tensor(visible)).all() or (visible < -1e-5).any():
        raise ValueError('invalid visibility values')
    background = build_background_masks(backend,ids,near=near,continuity=continuity)
    dynamic = torch.nonzero(gs.dygs).flatten(); dynamic_cpu=dynamic.cpu()
    candidates={}; pairs=[]; bad=0; examined=0
    for ix,uid in enumerate(ids):
        camera=backend.viewpoints[uid]; depth=torch.as_tensor(camera.depth,device=device).double()
        reliable=background[uid].to(device); h,w=depth.shape
        flags=torch.zeros(len(dynamic),dtype=torch.bool)
        if not bool(reliable.any()):
            candidates[uid]=flags;continue
        offset=gs.get_delta_xyz(ix).detach(); world=gs.get_xyz.detach().double().clone();world[gs.dygs]+=offset.double()
        w2c=torch.as_tensor(camera.w2c,device=device).double();means=world@w2c[:3,:3].T+w2c[:3,3]
        rotation=_quaternion_rotation(gs.get_temporal_rotation(uid).detach());rotation=w2c[:3,:3]@rotation
        scales=gs.get_scaling.detach().double();factor=rotation*scales[:,None,:]
        tiles=prepare_tiles(means,factor,reliable,fx=camera.fx,fy=camera.fy,cx=camera.cx,cy=camera.cy,near=near)
        ys_all,xs_all=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        rays_all=torch.stack(((xs_all-camera.cx)/camera.fx,(ys_all-camera.cy)/camera.fy,torch.ones_like(xs_all)),dim=-1).double()
        linear_all=ys_all*w+xs_all
        zhat=float(uid)/gs.nframes; birth=(gs._tstart.detach().flatten() <= zhat).cpu()
        selected=torch.as_tensor(visible[ix,dynamic_cpu.numpy()] >= min_visible) & birth
        bad+=int((selected & ~tiles['numeric'][dynamic_cpu]).sum())
        selected &= tiles['usable'][dynamic_cpu]
        for compact in torch.nonzero(selected).flatten().tolist():
            row=int(dynamic_cpu[compact]);x0,x1,y0,y1=tiles['boxes'][row].tolist()
            possible=reliable[y0:y1+1,x0:x1+1] & ray_front_inverse(
                rays_all[y0:y1+1,x0:x1+1],means[row],tiles['inverse'][row],
                depth[y0:y1+1,x0:x1+1],margin=margin,near=near)
            if not bool(possible.any()):continue
            linear=linear_all[y0:y1+1,x0:x1+1][possible];colors=torch.zeros_like(gs.get_xyz);colors[row]=1.
            with torch.no_grad():
                image=render(camera,gs,backend.pipeline_params,torch.zeros_like(backend.background),colors=colors,dx=offset,ds=0,dr=0)['render'][0]
                value=float(image.reshape(-1)[linear].sum())
            examined+=1
            if value>=min_free:
                flags[compact]=True;pairs.append({'uid':int(uid),'row':row,'pixels':linear.cpu().to(torch.int32),'weight':value})
        candidates[uid]=flags
        print('RAY_EVIDENCE',ix+1,'/',len(ids),'uid',uid,'candidate_pairs',len(pairs),flush=True)
    accepted=confirm_views(candidates); lookup={int(dynamic_cpu[i]) for i in torch.nonzero(accepted).flatten().tolist()}
    pairs=[p for p in pairs if p['row'] in lookup]
    sensitivity = {}
    for threshold in (.01, .1, 1.):
        selected = [p for p in pairs if p['weight'] >= threshold]
        seen = {}
        for item in selected:
            seen.setdefault(item['row'], set()).add(item['uid'])
        confirmed = {row for row, uids in seen.items() if len(uids) >= 2}
        sensitivity[str(threshold)] = {'confirmed_rows':len(confirmed), 'confirmed_camera_rows':sum(p['row'] in confirmed for p in selected)}
    return {'pairs':pairs,'accepted_dynamic':accepted,'background_masks':background,
            'counts':{'views':len(ids),'confirmed_rows':len(lookup),'confirmed_camera_rows':len(pairs),
                      'tested_joint_rows':examined,'unknown_invalid_or_near_plane':bad,
                      'visibility_cull_min':min_visible,'min_free_pixels':min_free,'threshold_sensitivity':sensitivity,
                      'background_reliable_pixels':{str(k):int(v.sum()) for k,v in background.items()},
                      'geometry':'full 3-sigma ray intersection in front of measured depth; proxy not density',
                      'background':'U-background, depth-continuous, bidirectional flow and rigid RGB-D consistency',
                      'confirmation':'at least two distinct source camera uids; novel never used'}}
