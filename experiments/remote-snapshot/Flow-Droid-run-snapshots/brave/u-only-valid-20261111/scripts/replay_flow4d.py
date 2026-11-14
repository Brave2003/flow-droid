"""Stored-archive pose replay for reconstruction; never uses dataset GT poses.

Run from DROID-W with the same flow-droid environment as run.py. This is an
offline map-quality experiment, not an online localization measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def replay_frame_ids(video, reader):
    from src.flow_droid.evaluation.trajectory import frame_ids
    ids=frame_ids(video['timestamps'])
    if not len(ids):
        raise ValueError('stored archive must contain at least one frame')
    if (len(ids)>1 and not np.all(ids[1:]>ids[:-1])) or (ids>=len(reader)).any():
        raise ValueError('stored frame IDs must be strictly increasing and within the dataset')
    if len(video['poses'])!=len(ids) or len(video['uncertainties'])!=len(ids):
        raise ValueError('stored frame IDs, poses and uncertainties must have equal lengths')
    return ids


def replay_observations(video, reader):
    for index,frame in enumerate(replay_frame_ids(video, reader)):
        frame=int(frame)
        _,rgb,depth,_=reader[frame]
        c2w=torch.from_numpy(np.asarray(video['poses'][index]).copy()).float()
        uncertainty=torch.from_numpy(np.asarray(video['uncertainties'][index]).copy()).float()
        yield frame,rgb.squeeze(0),depth,torch.linalg.inv(c2w),uncertainty


def replay_frame_limit(video_path, explicit):
    if explicit is not None:
        if explicit<1:
            raise ValueError('positive replay time horizon required')
        return int(explicit)
    source=Path(video_path).parent/'cfg.yaml'
    return yaml.safe_load(source.read_text()).get('max_frames') if source.is_file() else None


def main():
    timing_start=time.perf_counter()
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    from src import config
    from src.utils.common import setup_seed
    from src.utils.datasets import get_dataset
    from src.utils.camera_utils import Camera
    from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
    from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
    from src.flow_droid.mapping.u2d_runtime import validate_config, validate_output
    from src.flow_droid.mapping.mask_source import configure_mask_source

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/flow_droid/flow4d_backend.yaml')
    parser.add_argument('--video',required=True)
    parser.add_argument('--output',required=True,help='Exact run directory; no scene suffix is added')
    parser.add_argument('--device')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--refine-iterations',type=int,default=0)
    parser.add_argument('--time-horizon-frames',type=int,
                        help='Default: source run max_frames, otherwise complete dataset')
    parser.add_argument('--pose-provenance',default='unknown',
                        help='Source of the stored archive poses (default: unknown)')
    parser.add_argument('--mask-source', choices=('u_support', 'u_only', 'yolo', 'none'))
    parser.add_argument('--mask-cache', type=Path)
    args=parser.parse_args()
    if not args.pose_provenance.strip():
        parser.error('pose provenance must not be empty')
    cfg=config.load_config(args.config)
    if cfg['mapping'].get('backend')!='flow4d':
        parser.error('select the Flow4D shared-map profile')
    options=cfg['mapping']['flow4d']
    if options.get('observation_stride',0)!=0:
        parser.error('offline replay cannot add live observations: set observation_stride to 0 '
                     'and provide a prepared archive, or use the live path')
    options['refine_iterations']=args.refine_iterations
    if args.mask_source is not None:
        options['mask_source'] = args.mask_source
        if args.mask_cache is not None:
            options['mask_cache'] = str(args.mask_cache.resolve())
        configure_mask_source(options)
        if any(options.get(name, 0) for name in
               ('pose_window', 'prebirth_pose_iterations', 'geometric_pose_window', 'pose_feedback')):
            parser.error('mask-source comparison requires fixed poses and no pose feedback')
    if args.device:
        options['device']=args.device
    validate_config(cfg)
    output=Path(args.output)
    validate_output(cfg,output)
    output.mkdir(parents=True,exist_ok=True)
    cfg['setup_seed']=args.seed
    cfg['save_gt_poses']=False
    frame_limit=replay_frame_limit(args.video,args.time_horizon_frames)
    if frame_limit is not None:
        cfg['max_frames']=frame_limit
    config.save_config(cfg,str(output/'cfg.yaml'))
    setup_seed(args.seed)
    device=torch.device(options.get('device',cfg['device']))
    reader=get_dataset(cfg,device=device,rectify_depth=options.get('rectify_depth'))
    video=np.load(args.video)
    replay_frame_ids(video,reader)
    mask_manifest = None
    if args.mask_source == 'yolo':
        mask_manifest_path = Path(options['mask_cache']) / 'manifest.json'
        mask_manifest = json.loads(mask_manifest_path.read_text())
        if mask_manifest['frame_ids'] != replay_frame_ids(video, reader).tolist():
            raise ValueError('YOLO cache observations differ from the shared replay archive')
        for item in mask_manifest['masks']:
            path = Path(item['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'YOLO cache changed after preparation: {path}')
    replayed_frame_ids=[]
    torch.cuda.synchronize(device)
    timing_preparation=time.perf_counter()-timing_start
    started=time.perf_counter()
    backend=Flow4DBackend(options,device,output/'flow4d',nframes=len(reader))
    projection=projection_for_dataset(reader).to(device)
    for frame,rgb,depth,w2c,u in replay_observations(video,reader):
        w2c=w2c.to(device)
        camera=Camera(frame,rgb.to(device),depth.numpy(),w2c,projection,
                      reader.fx,reader.fy,reader.cx,reader.cy,reader.fovx,reader.fovy,
                      reader.H_out,reader.W_out,device=device)
        camera.update_RT(w2c[:3,:3],w2c[:3,3])
        backend.step(frame,camera,rgb,depth,u)
        replayed_frame_ids.append(frame)
    torch.cuda.synchronize(device)
    timing_incremental=time.perf_counter()-started
    timing_save_evaluate=0.0
    timing_refinement=0.0
    with torch.cuda.device(device):
        phase_start=time.perf_counter()
        backend.save('before_refine.pt')
        backend.save()
        backend.evaluate('before_refine',ground_truth=reader.poses)
        torch.cuda.synchronize(device)
        timing_save_evaluate+=time.perf_counter()-phase_start
        if args.refine_iterations:
            phase_start=time.perf_counter()
            backend.color_refinement(dynamic_network='offset')
            torch.cuda.synchronize(device)
            timing_refinement=time.perf_counter()-phase_start
            phase_start=time.perf_counter()
            backend.save()
            backend.evaluate('after_refine',ground_truth=reader.poses)
            torch.cuda.synchronize(device)
            timing_save_evaluate+=time.perf_counter()-phase_start
    manifest={'mode':'offline stored-archive pose replay; not causal online localization',
              'pose_provenance':args.pose_provenance,'replayed_frame_ids':replayed_frame_ids,
              'output':str(output.resolve()),'config_argument':args.config,
              'video':str(Path(args.video).resolve()),
              'video_sha256':hashlib.sha256(Path(args.video).read_bytes()).hexdigest(),
              'script_sha256':script_sha256,
              'seed':args.seed,'nodes':len(backend.viewpoints),
              'time_horizon_frames':backend.gaussians.nframes,
              'seconds':time.perf_counter()-started,
              'phase_seconds': {'preparation': timing_preparation, 'incremental_mapping_including_backend_initialization': timing_incremental, 'final_refinement': timing_refinement, 'checkpoint_saving_and_internal_evaluation': timing_save_evaluate, 'replay_end_to_end_before_manifest_write': time.perf_counter()-timing_start},
              'tracking_seconds': None,
              'peak_torch_cuda_bytes':torch.cuda.max_memory_allocated(device),
              'dataset_ground_truth_poses_used_for_mapping':False,
              'archive_ground_truth_poses_used':None,
              'ground_truth_usage':'dataset poses used for evaluation only; archive pose origin unknown',
              'tracking_claim':'input trajectory inherited; replay cannot demonstrate tracking improvement',
              'map_depth_source':'measured_rgbd'}
    if args.mask_source is not None:
        manifest['mask_source'] = args.mask_source
        manifest['flow_validity_masking'] = options['flow_validity_masking']
        manifest['mask_cache_manifest'] = mask_manifest
    manifest['depth_rectification']=bool(reader.rectify_depth_for_sensor)
    (output/'replay_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
