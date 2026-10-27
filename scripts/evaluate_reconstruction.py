"""Evaluate non-keyframe mapping inputs without fitting pose, color or exposure."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from src import config
    from src.utils.datasets import get_dataset
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.evaluation.reconstruction import evaluate_heldout
    from src.flow_droid.evaluation.run_report import load_registered_tum,source_record

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True,help='Frontend run with cfg.yaml and traj/est_poses_full.txt')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--save-images',action='store_true')
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('choose a fresh held-out output directory')
    cfg=config.load_config(str(args.source_run/'cfg.yaml'))
    cfg['save_gt_poses']=False
    reader=get_dataset(cfg,device=args.device)
    trajectory=args.source_run/'traj/est_poses_full.txt'
    ids,poses=load_registered_tum(trajectory,index_column=True)
    started=time.perf_counter()
    backend=load_map(args.checkpoint,args.output/'render_state',args.device)
    if backend.gaussians.nframes!=len(reader):
        parser.error('checkpoint time horizon must match the source reader')
    report=evaluate_heldout(backend,reader,ids,poses,args.output,save_images=args.save_images)
    paths=[Path(__file__),Path('src/flow_droid/evaluation/reconstruction.py'),
           Path('src/flow_droid/mapping/checkpoint.py'),Path('src/flow_droid/mapping/photometric.py')]
    manifest={'checkpoint':source_record(args.checkpoint),'source_trajectory':source_record(trajectory),
              'source_config':source_record(args.source_run/'cfg.yaml'),
              'evaluation_source_hashes':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              'training_source':backend.training_source_provenance,
              'render_source_hashes':backend.source_hashes,
              'optimization_steps':0,'ground_truth_usage':'metrics only',
              'seconds':time.perf_counter()-started,'evaluated_frames':len(report['frames'])}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps({'mean':report['mean'],'manifest':manifest},indent=2))


if __name__=='__main__':
    main()
