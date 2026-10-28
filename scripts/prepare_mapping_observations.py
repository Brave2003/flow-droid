"""Prepare denser OFFLINE mapping inputs from a retained final DROID run.

Does not estimate new poses, use GT, alter frontend state or run a second mapper.
Uncertainty on additional observations is a past-keyframe RAFT warp, not a new
DROID uncertainty prediction. Mapping and inference costs must both be reported.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from src import config
    from src.utils.datasets import get_dataset
    from src.flow_droid.evaluation.run_report import load_registered_tum,source_record
    from src.flow_droid.mapping.observations import observation_ids,warp_uncertainty
    from src.flow_droid.mapping.u2d_flow import FlowEstimator
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stride',type=int,default=3)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--raft-weights',default='pretrained/raft-things.pth')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('choose a fresh observation output directory')
    cfg=config.load_config(str(args.source_run/'cfg.yaml'));cfg['save_gt_poses']=False
    reader=get_dataset(cfg,args.device)
    video_path=args.source_run/'video.npz';trajectory=args.source_run/'traj/est_poses_full.txt'
    with np.load(video_path) as video:
        original=video['timestamps'];uncertainties=video['uncertainties'].copy()
    nodes=observation_ids(len(reader),original,args.stride)
    original=original.astype(int)
    ids,poses=load_registered_tum(trajectory,index_column=True);lookup=dict(zip(ids,poses))
    if not set(nodes).issubset(lookup):
        parser.error('source requires final estimated poses for all selected observations')
    args.output.mkdir(parents=True,exist_ok=True)
    config.save_config(cfg,str(args.output/'cfg.yaml'))
    started=time.perf_counter()
    flow=FlowEstimator(args.raft_weights,args.device,scale=1.,iterations=20)
    values=[];sources=[];calls=0
    for frame in nodes:
        index=int(np.searchsorted(original,frame,side='right')-1)
        u=torch.as_tensor(uncertainties[index],device=args.device)
        if frame!=original[index]:
            _,rgb,_,_=reader[frame];_,previous,_,_=reader[int(original[index])]
            displacement=flow(rgb.squeeze(0),previous.squeeze(0));calls+=1
        else:
            displacement=torch.zeros(2,reader.H_out,reader.W_out,device=args.device)
        values.append(warp_uncertainty(u,displacement).cpu().numpy())
        sources.append(int(original[index]))
    np.savez_compressed(args.output/'video.npz',timestamps=np.array(nodes),
                        poses=np.stack([lookup[f] for f in nodes]),uncertainties=np.stack(values))
    manifest={'mode':'offline final DROID poses; not causal online mapping',
              'source_video':source_record(video_path),'source_trajectory':source_record(trajectory),
              'source_config':source_record(args.source_run/'cfg.yaml'),
              'script':source_record(__file__),
              'sampling_source':source_record('src/flow_droid/mapping/observations.py'),
              'frame_ids':nodes,'uncertainty_source_frame_ids':sources,
              'time_horizon_frames':len(reader),'stride':args.stride,
              'uncertainty':'original keyframe U; current-to-past RGB flow warp at additional observations',
              'raft_calls':calls,'raft_sha256':flow.weight_sha256,
              'seconds':time.perf_counter()-started,'ground_truth_usage':'none'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
