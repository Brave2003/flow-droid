#!/usr/bin/env python3
"""Read-only pose and reconstruction collection for the localization matrix."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.flow_droid.evaluation.run_report import load_registered_tum
from src.flow_droid.evaluation.trajectory import evaluate_poses, validate_poses, frame_ids
from src.flow_droid.evaluation.gt_normalization import CONVENTION, normalize_gt, stamp_convention

SCENES = {'bonn_synchronous':332, 'bonn_synchronous2':358, 'bonn_placing_nonobstructing_box2':677}
ARMS = ('baseline','bootstrap','ba_weights','geometry_window','information_keyframes','bootstrap_ba_weights')
METRICS = ('psnr_raw','psnr_observed','psnr_raw_full','psnr_observed_full','ssim_raw','ssim_observed',
           'lpips_raw','lpips_observed','depth_l1_raw','depth_l1_expected')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576), b''): h.update(part)
    return h.hexdigest()


def common_nt(count, lists):
    union=set()
    for nodes in lists:
        for node in nodes:
            if int(node)!=node or not 0 <= int(node) < count: raise ValueError('invalid training frame')
            union.add(int(node))
    return sorted(set(range(count))-union)


def time_pairs(timestamps, ids, interval=1.0, tolerance=.03):
    ts=np.asarray(timestamps,dtype=np.float64); ids=np.asarray(ids,dtype=int)
    if interval <= 0 or tolerance < 0 or len(ts) < 2 or not np.all(np.diff(ts)>0):
        raise ValueError('timestamps must increase, interval positive, tolerance nonnegative')
    if len(set(ids)) != len(ids) or np.any(ids<0) or np.any(ids>=len(ts)):
        raise ValueError('invalid frame IDs')
    ids=np.sort(ids); available=ts[ids]; result=[]
    for pos,frame in enumerate(ids):
        target=ts[frame]+interval; i=int(np.searchsorted(available,target))
        candidates=[j for j in (i-1,i) if pos < j < len(ids)]
        if not candidates: continue
        j=min(candidates,key=lambda k:abs(available[k]-target)); dt=float(available[j]-ts[frame])
        if abs(dt-interval)<=tolerance: result.append((int(frame),int(ids[j]),dt))
    return result


def metrics_complete(payload, count):
    rows=payload.get('frames',[])
    return (payload.get('frame_count')==count and len(rows)==count
            and sorted(r.get('frame_id') for r in rows)==list(range(count))
            and all(r.get(k) is not None and math.isfinite(r[k]) for r in rows
                    for k in ('lpips_raw','lpips_observed','ssim_raw','ssim_observed','psnr_raw','psnr_observed',
                              'psnr_raw_full','psnr_observed_full','depth_l1_raw','depth_l1_expected')))


def reader_timestamps(reader, folder):
    # Match actual RGB paths selected by the dataset, after its depth/GT association and FPS filtering.
    lookup={}
    for line in (Path(folder)/'rgb.txt').read_text().splitlines():
        s=line.split()
        if not s or s[0].startswith('#'): continue
        if len(s)<2: raise ValueError('invalid rgb.txt row')
        key=str((Path(folder)/s[1]).resolve())
        if key in lookup: raise ValueError('duplicate RGB path in rgb.txt')
        lookup[key]=float(s[0])
    result=[lookup[str(Path(path).resolve())] for path in reader.color_paths]
    if not np.isfinite(result).all() or not np.all(np.diff(result)>0): raise ValueError('invalid RGB timestamps')
    return result


def pose_report(ids, poses, gt, timestamps, interval=1., tolerance=.03):
    ids=frame_ids(ids); poses=validate_poses(poses); gt=validate_poses(gt)
    if len(ids)!=len(poses) or len(ids)<3 or np.any(ids>=len(gt)):
        raise ValueError('trajectory needs at least three associated poses')
    order=np.argsort(ids); ids=ids[order]; poses=poses[order]
    est=poses[:,:3,3]; ref=gt[ids,:3,3]; x=est-est.mean(axis=0); y=ref-ref.mean(axis=0)
    rank_est=np.linalg.matrix_rank(x,tol=1e-9); rank_gt=np.linalg.matrix_rank(y,tol=1e-9)
    if rank_est>=2 and rank_gt>=2:
        report=evaluate_poses(ids,poses,gt)
    else:
        # Translation positions do not identify a unique alignment rotation.
        # Use the first valid orientation as gauge so SE3 position and RPE remain reportable.
        rotation=gt[ids[0],:3,:3]@poses[0,:3,:3].T
        translation=ref.mean(axis=0)-rotation@est.mean(axis=0)
        errors=np.linalg.norm(est@rotation.T+translation-ref,axis=1)
        delta_est=np.linalg.inv(poses[:-1])@poses[1:]
        delta_gt=np.linalg.inv(gt[ids[:-1]])@gt[ids[1:]]
        rel=np.linalg.inv(delta_gt)@delta_est
        rt=np.linalg.norm(rel[:,:3,3],axis=1)
        rr=np.degrees(np.arccos(np.clip((np.trace(rel[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
        report={'protocol':'explicit dataset frame IDs; C2W meters; SE(3), no scale fit',
                'matched':len(ids),'matched_frame_ids':ids.tolist(),
                'alignment':{'type':'se3_first_orientation_gauge','scale':1.,'scale_estimated':False,
                  'rotation':rotation.tolist(),'translation':translation.tolist(),
                  'note':'position alignment rotation underconstrained; fixed using the first pose orientations'},
                'ate':{'rmse_m':float(np.sqrt(np.mean(errors**2))),'mean_m':float(errors.mean()),
                       'median_m':float(np.median(errors)),'max_m':float(errors.max())},
                'rpe':{'basis':'consecutive matched poses','pairs':len(rt),
                       'frame_pairs':np.stack([ids[:-1],ids[1:]],axis=1).tolist(),
                       'translation_errors_m':rt.tolist(),'rotation_errors_deg':rr.tolist(),
                       'translation_rmse_m':float(np.sqrt(np.mean(rt**2))),
                       'rotation_rmse_deg':float(np.sqrt(np.mean(rr**2)))},
                'frames':[{'frame_id':int(i),'ate_m':float(e)} for i,e in zip(ids,errors)]}
    # This fitted-scale metric is diagnostic only; report degeneracy rather than NaN.
    if rank_est<2 or rank_gt<2:
        report['sim3_diagnostic']={'status':'unobservable: stationary or collinear position support',
                                   'scale':None,'ate_rmse_m':None}
    else:
        u,singular,vt=np.linalg.svd(x.T@y); fix=np.eye(3); fix[2,2]=np.linalg.det(vt.T@u.T)
        rotation=vt.T@fix@u.T; scale=float(np.sum(singular*np.diag(fix))/np.sum(x*x))
        translation=ref.mean(axis=0)-scale*rotation@est.mean(axis=0)
        errors=np.linalg.norm(scale*est@rotation.T+translation-ref,axis=1)
        report['sim3_diagnostic']={'status':'estimated','scale':scale,'ate_rmse_m':float(np.sqrt(np.mean(errors**2))),
                                   'interpretation':'diagnostic only; scale is fitted'}
    report['ground_truth_convention']=CONVENTION
    lookup={int(i):p for i,p in zip(ids,poses)}
    pairs=time_pairs(timestamps,ids,interval,tolerance)
    trans=[]; rot=[]
    for a,b,_ in pairs:
        err=np.linalg.inv(np.linalg.inv(gt[a])@gt[b]) @ (np.linalg.inv(lookup[a])@lookup[b])
        trans.append(float(np.linalg.norm(err[:3,3])))
        rot.append(float(np.degrees(np.arccos(np.clip((np.trace(err[:3,:3])-1)/2,-1,1)))))
    report['rpe_fixed_time']={'target_seconds':interval,'tolerance_seconds':tolerance,
      'pairs':[{'frame_a':a,'frame_b':b,'seconds':dt} for a,b,dt in pairs],
      'translation_rmse_m':float(np.sqrt(np.mean(np.square(trans)))) if trans else None,
      'rotation_rmse_deg':float(np.sqrt(np.mean(np.square(rot)))) if rot else None,
      'translation_errors_m':trans,'rotation_errors_deg':rot}
    return report


def load_checkpoint(path):
    import torch
    return torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)


def node_trajectories(checkpoint, gt, timestamps):
    """Evaluate actual checkpoint camera nodes, with source and active kept distinct."""
    ids=[int(i) for i in checkpoint['kf_list']]
    if len(ids)!=len(set(ids)) or any(i<0 or i>=len(gt) for i in ids):
        raise ValueError('invalid checkpoint node IDs')
    ids=sorted(ids); cameras=checkpoint['cameras']
    if len(ids)<3:
        return {'frame_ids':ids,'scope':'actual saved mapper nodes only',
                'unavailable_reason':'fewer than three nodes'}
    source=[]; active=[]
    for i in ids:
        camera=cameras[i] if i in cameras else cameras[str(i)]
        for key,target in [('source_w2c',source),('w2c',active)]:
            if key not in camera: raise ValueError(f'node {i} missing {key}')
            matrix=np.asarray(camera[key],dtype=np.float64)
            target.append(np.linalg.inv(matrix))
    return {'frame_ids':ids,'scope':'actual saved mapper nodes only, not full-frame',
            'source':pose_report(ids,source,gt,timestamps),
            'active':pose_report(ids,active,gt,timestamps)}


def trajectory(run, output, active=None):
    """Evaluate all trajectory scopes against numerically normalized reader GT."""
    from src import config
    from src.utils.datasets import get_dataset
    run=Path(run);output=Path(output);active=Path(active) if active else None
    if output.exists():raise FileExistsError(f'refusing to overwrite trajectory result {output}')
    cfg=config.load_config(str(run/'cfg.yaml'));cfg['save_gt_poses']=False
    reader=get_dataset(cfg,device='cpu',rectify_depth=True)
    expected=SCENES[cfg['scene']]
    if len(reader)!=expected:raise ValueError('reader frame count differs from declared complete scene')
    times=reader_timestamps(reader,cfg['data']['input_folder']);gt,gt_metadata=normalize_gt(reader.poses)
    ids,poses=load_registered_tum(run/'traj/est_poses_full.txt',index_column=True)
    if sorted(ids.tolist())!=list(range(expected)):raise ValueError('source trajectory incomplete')
    pins={'type':'integrated_native',
          'adapter_sha256':sha(ROOT/'src/flow_droid/evaluation/gt_normalization.py'),
          'wrapper_sha256':sha(ROOT/'scripts/run_localization_four_matrix.py'),
          'evaluator_sha256':sha(Path(__file__))}
    out={'protocol':'GT only used for evaluation; scale fixed to 1; uniform numerical GT SO(3) projection',
         'ground_truth_convention':CONVENTION,'gt_normalization':gt_metadata,'adapter_pins':dict(pins),
         'rgb_timestamps_seconds':times,'reader_frames':expected,
         'source_filled_offline':pose_report(ids,poses,gt,times),
         'source_sha256':sha(run/'traj/est_poses_full.txt'),
         'effective_config_sha256':sha(run/'cfg.yaml'),
         'groundtruth_input_sha256':sha(Path(cfg['data']['input_folder'])/'groundtruth.txt')}
    checkpoint=load_checkpoint(run/'flow4d/flow4d_map.pt')
    out['mapper_nodes']=node_trajectories(checkpoint,gt,times)
    out['mapper_nodes']['checkpoint_sha256']=sha(run/'flow4d/flow4d_map.pt')
    causal=run/'causal_trajectory.jsonl'
    if not causal.is_file():raise ValueError('causal journal missing')
    rows=[json.loads(line) for line in causal.read_text().splitlines()]
    if [r['frame_id'] for r in rows]!=list(range(expected)):raise ValueError('causal journal frame coverage incomplete')
    allowed=('warmup','failed','tracked_local','tracked_keyframe')
    if any(r['status'] not in allowed for r in rows):raise ValueError('unknown causal journal status')
    valid=[r for r in rows if r['status'] in ('tracked_local','tracked_keyframe')]
    out['causal_coverage']={key:sum(r['status']==key for r in rows) for key in allowed}
    out['causal_coverage']['tracked']=len(valid);out['causal_sha256']=sha(causal)
    if len(valid)>=3:out['causal_online']=pose_report([r['frame_id'] for r in valid],[r['c2w'] for r in valid],gt,times)
    if active:
        manifest=json.loads((active/'manifest.json').read_text())
        if manifest.get('status')!='complete' or manifest.get('frame_count')!=expected:raise ValueError('active full trajectory incomplete')
        if (manifest.get('input_checkpoint_sha256')!=out['mapper_nodes']['checkpoint_sha256']
                or manifest.get('source_trajectory_sha256')!=out['source_sha256']
                or manifest.get('source_config_sha256')!=out['effective_config_sha256']):
            raise ValueError('active input checkpoint/source/config hash mismatch')
        source=active/'traj/est_poses_full.txt';audit=active/'frame_audit.jsonl'
        if manifest.get('trajectory_sha256')!=sha(source) or manifest.get('frame_audit_sha256')!=sha(audit):
            raise ValueError('active trajectory or audit hash mismatch')
        audit_rows=[json.loads(line) for line in audit.read_text().splitlines()]
        if [r['frame_id'] for r in audit_rows]!=list(range(expected)):raise ValueError('active audit frame coverage incomplete')
        a_ids,a_poses=load_registered_tum(source,index_column=True)
        if sorted(a_ids.tolist())!=list(range(expected)):raise ValueError('active trajectory frame coverage incomplete')
        out['active_final_map_offline_pose_only']=pose_report(a_ids,a_poses,gt,times)
        out['active_sha256']=sha(source);out['active_manifest']=manifest
    stamp_convention(out)
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+f'.{os.getpid()}.tmp')
    try:
        with tmp.open('x') as f:f.write(json.dumps(out,indent=2,allow_nan=False)+'\n')
        os.link(tmp,output)  # atomic no-overwrite in the same directory
    finally:
        if tmp.exists():tmp.unlink()

def make_adapter(run, baseline, output):
    output.mkdir(parents=True,exist_ok=False); (output/'traj').mkdir()
    shutil.copyfile(run/'cfg.yaml',output/'cfg.yaml')
    shutil.copyfile(baseline/'traj/est_poses_full.txt',output/'traj/est_poses_full.txt')
    (output/'adapter_manifest.json').write_text(json.dumps({'run_config':str(run/'cfg.yaml'),
      'baseline_trajectory':str(baseline/'traj/est_poses_full.txt'), 'config_sha256':sha(output/'cfg.yaml'),
      'trajectory_sha256':sha(output/'traj/est_poses_full.txt')},indent=2)+'\n')


def collect(root):
    report={}
    for scene,count in SCENES.items():
        scene_results={}
        for arm in ARMS:
            p=root/'evaluation'/scene/arm
            own=json.loads((p/'own_source/metrics.json').read_text()); common=json.loads((p/'common_source/metrics.json').read_text())
            if not metrics_complete(own,count) or not metrics_complete(common,count):
                raise ValueError(f'{scene}/{arm}: incomplete frame/LPIPS coverage')
            scene_results[arm]={'own_source':own,'common_source':common}
        nt=common_nt(count,[scene_results[a]['own_source']['training_frame_ids'] for a in ARMS])
        if not nt: raise ValueError(f'{scene}: common NT is empty')
        report[scene]={'ground_truth_convention':CONVENTION,
                       'common_nontraining_frame_ids':nt,'arms':{}}
        for arm,results in scene_results.items():
            scopes={}
            for name,payload in results.items():
                rows=payload['frames']; selected=[row for row in rows if row['frame_id'] in set(nt)]
                def aggregate(rs):
                    return {k:{'mean':float(np.mean([r[k] for r in rs if r.get(k) is not None and math.isfinite(r[k])])) if any(r.get(k) is not None and math.isfinite(r[k]) for r in rs) else None,
                               'coverage':sum(r.get(k) is not None and math.isfinite(r[k]) for r in rs)} for k in METRICS}
                scopes[name]={'all':aggregate(rows),'common_nontraining':aggregate(selected), 'hashes':payload['hashes']}
            arm_path=root/'evaluation'/scene/arm
            scopes['trajectory']=json.loads((arm_path/'trajectory.json').read_text())
            scopes['training']=json.loads((arm_path/'training/training_evidence.json').read_text())
            report[scene]['arms'][arm]=scopes
    path=root/'matrix_reconstruction_summary.json'; path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('trajectory'); a.add_argument('--run',type=Path,required=True); a.add_argument('--output',type=Path,required=True); a.add_argument('--active',type=Path)
    a=sub.add_parser('adapter'); a.add_argument('--run',type=Path,required=True); a.add_argument('--baseline',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('collect'); a.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    if a.command=='trajectory': trajectory(a.run,a.output,a.active)
    elif a.command=='adapter': make_adapter(a.run,a.baseline,a.output)
    else: collect(a.root)
if __name__=='__main__': main()
