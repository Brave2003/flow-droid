"""Fixed final-DROID-trajectory reconstruction; never uses dataset GT poses.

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


def replay_observations(video, reader):
    for index,value in enumerate(video['timestamps']):
        frame=int(value)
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
    from src import config
    from src.utils.common import setup_seed
    from src.utils.datasets import get_dataset
    from src.utils.camera_utils import Camera
    from src.flow_droid.mapping.flow4d_backend import Flow4DBackend
    from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
    from src.flow_droid.mapping.u2d_runtime import validate_config, validate_output

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/flow_droid/flow4d_backend.yaml')
    parser.add_argument('--video',required=True)
    parser.add_argument('--output',required=True,help='Exact run directory; no scene suffix is added')
    parser.add_argument('--device')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--refine-iterations',type=int,default=0)
    parser.add_argument('--time-horizon-frames',type=int,
                        help='Default: source run max_frames, otherwise complete dataset')
    args=parser.parse_args()
    cfg=config.load_config(args.config)
    if cfg['mapping'].get('backend')!='flow4d':
        parser.error('select the Flow4D shared-map profile')
    options=cfg['mapping']['flow4d']
    options['refine_iterations']=args.refine_iterations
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
    with torch.cuda.device(device):
        backend.save('before_refine.pt')
        backend.save()
        backend.evaluate('before_refine',ground_truth=reader.poses)
        if args.refine_iterations:
            backend.color_refinement(dynamic_network='offset')
            backend.save()
            backend.evaluate('after_refine',ground_truth=reader.poses)
    manifest={'mode':'offline final-DROID-pose replay; not causal online localization',
              'output':str(output.resolve()),'config_argument':args.config,
              'video':str(Path(args.video).resolve()),
              'video_sha256':hashlib.sha256(Path(args.video).read_bytes()).hexdigest(),
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'seed':args.seed,'nodes':len(backend.viewpoints),
              'time_horizon_frames':backend.gaussians.nframes,
              'seconds':time.perf_counter()-started,
              'peak_torch_cuda_bytes':torch.cuda.max_memory_allocated(device),
              'ground_truth_poses_used':False,'ground_truth_usage':'evaluation only',
              'tracking_claim':'input trajectory inherited; replay cannot demonstrate tracking improvement',
              'map_depth_source':'measured_rgbd'}
    manifest['depth_rectification']=bool(reader.rectify_depth_for_sensor)
    (output/'replay_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
