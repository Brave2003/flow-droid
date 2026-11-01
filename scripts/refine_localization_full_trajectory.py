"""Refine each source pose against a frozen final static map; offline, not tracking."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import minimum_filter, maximum_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def _pose(value):
    pose=np.asarray(value,dtype=np.float64)
    if (pose.shape!=(4,4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3],[0,0,0,1],atol=1e-6)
            or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3,:3]),1,atol=1e-4)):
        raise ValueError('invalid finite rigid C2W pose')
    return pose


def refine_all_frames(source_poses, optimize):
    """Call the optimizer on every actual frame, preserving source on rejection."""
    source=np.asarray(source_poses,dtype=np.float64)
    if source.ndim!=3 or source.shape[1:]!=(4,4):raise ValueError('expected Nx4x4 source poses')
    refined=[]; rows=[]
    for frame,pose in enumerate(source):
        before=_pose(pose).copy();result=optimize(frame,before.copy());accepted=bool(result['accepted'])
        after=_pose(result['c2w']).copy() if accepted else before.copy()
        relative=np.linalg.inv(before)@after
        rows.append({'frame_id':frame,'accepted':accepted,'fallback':not accepted,
                     'reason':str(result.get('reason','accepted' if accepted else 'not_accepted')),
                     'support':int(result.get('support',0)),
                     'translation_change_m':float(np.linalg.norm(relative[:3,3])),
                     'rotation_change_deg':float(np.degrees(Rotation.from_matrix(relative[:3,:3]).magnitude()))})
        refined.append(after)
    return np.stack(refined),rows


def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def static_depth_candidates(depth, intrinsics, source_c2w, map_tree, *, stride=4):
    """Conservative map-supported samples, not semantic static ground truth."""
    depth=np.asarray(depth,dtype=np.float64);h,w=depth.shape;fx,fy,cx,cy=map(float,intrinsics)
    valid=np.isfinite(depth)&(depth>.01)
    low=minimum_filter(np.where(valid,depth,1e6),size=3,mode='constant',cval=1e6)
    high=maximum_filter(np.where(valid,depth,0),size=3,mode='constant',cval=0)
    mask=(minimum_filter(valid.astype(np.uint8),size=3,mode='constant',cval=0)>0)&((high-low)<=.1)
    sampled=np.zeros((h,w),bool);sampled[::stride,::stride]=True;mask &= sampled
    y,x=np.nonzero(mask);result=np.zeros((h,w),bool)
    if len(x) and map_tree is not None:
        z=depth[y,x];local=np.stack(((x-cx)*z/fx,(y-cy)*z/fy,z),axis=1)
        world=local@source_c2w[:3,:3].T+source_c2w[:3,3]
        distance,_=map_tree.query(world,k=1,workers=1)
        keep=np.isfinite(distance)&(distance<=.1);result[y[keep],x[keep]]=True
    return result


def main():
    import torch
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    from src import config
    from src.utils.datasets import get_dataset
    from src.flow_droid.evaluation.run_report import load_registered_tum
    from scripts.evaluate_full_sequence import pose_lookup_for_frames
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.mapping.geometric_pose_window import (observation_from_camera,
        static_map_points, optimize_geometric_window)

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):parser.error('output must be fresh')
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter(); checkpoint_hash=_sha(args.checkpoint)
    script_hash=_sha(Path(__file__))
    geometry_path=ROOT/'src/flow_droid/mapping/geometric_pose_window.py'
    geometry_hash=_sha(geometry_path)
    cfg_path=args.source_run/'cfg.yaml';source_path=args.source_run/'traj'/'est_poses_full.txt'
    cfg_hash,source_hash=_sha(cfg_path),_sha(source_path)
    cfg=config.load_config(str(cfg_path));cfg['save_gt_poses']=False
    reader=get_dataset(cfg,device=args.device,rectify_depth=True)
    ids,poses=load_registered_tum(source_path,index_column=True)
    _,lookup=pose_lookup_for_frames(len(reader),ids,poses)
    source=np.stack([lookup[i] for i in range(len(reader))])
    backend=load_map(args.checkpoint,args.output/'render_state',args.device)
    if backend.gaussians.nframes!=len(reader):raise ValueError('checkpoint and reader length differ')
    points=static_map_points(backend.gaussians,max_points=100000).detach().cpu()
    array=points.numpy();tree=cKDTree(array) if len(array) else None
    timestamps=[]; details=[]

    def optimize(frame, c2w):
        # The reader's fourth field is registered GT; it is deliberately discarded.
        _,_,depth,_=reader[frame]
        timestamp=Path(reader.color_paths[frame]).stem;timestamps.append(timestamp)
        depth=depth.detach().cpu().numpy();intrinsics=(reader.fx,reader.fy,reader.cx,reader.cy)
        # The optimizer reprojects matched map points into this mask; therefore
        # it must represent all verified pixels, not only the sampling grid.
        candidate=static_depth_candidates(depth,intrinsics,c2w,tree,stride=1)
        w2c=torch.as_tensor(np.linalg.inv(c2w),dtype=torch.float64)
        camera=SimpleNamespace(uid=frame,depth=depth,motion_mask=torch.from_numpy(candidate),
              fx=reader.fx,fy=reader.fy,cx=reader.cx,cy=reader.cy,source_w2c=w2c.clone(),w2c=w2c.clone())
        observation=observation_from_camera(camera,max_points=512)
        result,report=optimize_geometric_window([observation],points,anchor_uid=None,fixed_uids=())
        accepted=report.get('status')=='optimized' and int(report.get('accepted_steps',0))>0 and frame in result
        support=int(report.get('map_correspondences',0))
        if isinstance(report.get('per_camera'),dict):
            item=report['per_camera'].get(frame,report['per_camera'].get(str(frame),{}))
            if isinstance(item,dict):support=int(item.get('support',item.get('map_correspondences',support)))
        details.append(report)
        return {'accepted':accepted,'c2w':np.linalg.inv(result[frame].detach().cpu().numpy()) if accepted else c2w,
                'support':support,'reason':report.get('fallback') or report.get('status','unknown')}

    refined,rows=refine_all_frames(source,optimize)
    if len(rows)!=len(reader) or len(timestamps)!=len(reader):raise RuntimeError('incomplete frame processing')
    (args.output/'traj').mkdir()
    trajectory=args.output/'traj'/'est_poses_full.txt'
    with trajectory.open('x') as handle:
        for i,pose in enumerate(refined):
            quat=Rotation.from_matrix(pose[:3,:3]).as_quat()
            handle.write(f'{i} '+' '.join(f'{x:.12g}' for x in np.r_[pose[:3,3],quat])+'\n')
    shutil.copyfile(cfg_path,args.output/'cfg.yaml')
    with (args.output/'frame_audit.jsonl').open('x') as handle:
        for row,stamp in zip(rows,timestamps):row['timestamp']=stamp;handle.write(json.dumps(row,allow_nan=False)+'\n')
    def jsonable(v):
        if torch.is_tensor(v):return v.detach().cpu().tolist()
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
        return v
    with (args.output/'optimizer_reports.jsonl').open('x') as handle:
        for frame,report in enumerate(details):handle.write(json.dumps({'frame_id':frame,'report':jsonable(report)},allow_nan=False)+'\n')
    if (_sha(args.checkpoint)!=checkpoint_hash or _sha(source_path)!=source_hash
            or _sha(cfg_path)!=cfg_hash or _sha(Path(__file__))!=script_hash
            or _sha(geometry_path)!=geometry_hash):
        raise RuntimeError('input changed during refinement')
    import diff_gaussian_rasterization._C as native
    manifest={'status':'complete','mode':'offline per-frame pose-only against frozen final static map; not tracker feedback',
              'input_checkpoint':str(args.checkpoint.resolve()),'input_checkpoint_sha256':checkpoint_hash,
              'source_trajectory_sha256':source_hash,'source_config_sha256':cfg_hash,
              'trajectory_sha256':_sha(trajectory),'frame_audit_sha256':_sha(args.output/'frame_audit.jsonl'),
              'optimizer_reports_sha256':_sha(args.output/'optimizer_reports.jsonl'),
              'source_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'native_path':native.__file__,'native_sha256':_sha(Path(native.__file__)),
              'script_sha256':script_hash,'geometry_module_sha256':geometry_hash,
              'frame_count':len(reader),'accepted':sum(r['accepted'] for r in rows),
              'fallback':sum(r['fallback'] for r in rows),'static_map_points':len(array),
              'candidate_gate':'source-projected measured depth, 3x3 valid continuous <=0.1m, static-map nearest <=0.1m; not semantic static ground truth',
              'relative_edges':0,'ground_truth_usage':'none in correction or acceptance',
              'seconds':time.perf_counter()-started,'peak_torch_cuda_bytes':int(torch.cuda.max_memory_allocated(args.device))}
    temp=args.output/'manifest.json.tmp';temp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');temp.replace(args.output/'manifest.json')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
