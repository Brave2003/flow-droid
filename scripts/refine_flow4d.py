"""Fork a fixed saved map for controlled refinement; no online SLAM resume."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from src import config
    from src.utils.common import setup_seed
    from src.utils.datasets import get_dataset
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.evaluation.run_report import source_record
    import torch

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--iterations',type=int,default=1500)
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--consistent-exposure',action='store_true')
    parser.add_argument('--isotropic-weight',type=float)
    parser.add_argument('--geometry-depth',choices=['accumulated','expected'])
    parser.add_argument('--view-limit',type=int,help='Training views per refinement step; zero keeps source limit10')
    parser.add_argument('--keyframes-only',action='store_true')
    args=parser.parse_args()
    if args.iterations<1 or (args.view_limit is not None and args.view_limit<0) or (args.output.exists() and any(args.output.iterdir())):
        parser.error('positive budget and fresh output required')
    setup_seed(args.seed)
    cfg=config.load_config(str(args.source_run/'cfg.yaml'));cfg['save_gt_poses']=False
    reader=get_dataset(cfg,device=args.device)
    options={'refine_iterations':args.iterations,'refine_exposure':args.consistent_exposure}
    if args.consistent_exposure:
        options['persistent_exposure']=True
    if args.isotropic_weight is not None:
        options['isotropic_weight']=args.isotropic_weight
    if args.geometry_depth is not None:
        options['geometry_depth']=args.geometry_depth
    if args.view_limit is not None:
        options['refine_view_limit']=args.view_limit
    started=time.perf_counter()
    backend=load_map(args.checkpoint,args.output/'flow4d',args.device,trainable=True,overrides=options)
    if args.keyframes_only:
        observations = args.source_run/'flow4d'/'observations.jsonl'
        additional = set()
        if observations.is_file():
            for line in observations.read_text().splitlines():
                record = json.loads(line)
                if record.get('status') == 'completed' and record.get('kind') == 'additional':
                    additional.add(int(record['frame_id']))
        backend.refinement_view_ids = [frame for frame in backend.viewpoints if frame not in additional]
    backend.save('fork_start.pt')
    backend.evaluate('before_refine',ground_truth=reader.poses)
    backend.color_refinement(dynamic_network='offset')
    backend.save()
    backend.evaluate('after_refine',ground_truth=reader.poses)
    manifest={'mode':'fixed-map refinement fork, not SLAM resume','checkpoint':source_record(args.checkpoint),
              'source_config':source_record(args.source_run/'cfg.yaml'),'seed':args.seed,
              'additional_refinement_iterations':args.iterations,'keyframes_only':args.keyframes_only,
              'effective_options':backend.options,
              'ground_truth_usage':'evaluation only','seconds':time.perf_counter()-started,
              'peak_torch_cuda_bytes':torch.cuda.max_memory_allocated(backend.device)}
    (args.output/'refine_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
