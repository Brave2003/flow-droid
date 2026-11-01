"""Offline fixed-map deformation-prior refinement, using the existing fork workflow."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PARENT_SHA = '0d46f71f209967b284ae7f599f9f2d79f71e8a1235a1b5622688e139f454f231'
NATIVE_SHA = 'a77f892a6ddd96884d48aec092c9e58da8b6b8e10be9dc116ff9a25aad7ddcbb'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-npz', type=Path)
    parser.add_argument('--reference-json', type=Path)
    parser.add_argument('--scale-weight', type=float, default=0.)
    parser.add_argument('--edge-weight', type=float, default=0.)
    parser.add_argument('--scale-scope', choices=('all','supported'), default='supported')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--iterations', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=43)
    args = parser.parse_args()
    if (args.iterations < 1 or args.seed != 43
            or any(not math.isfinite(x) or x < 0 for x in (args.scale_weight,args.edge_weight))
            or (args.output.exists() and any(args.output.iterdir()))):
        parser.error('positive budget, seed43, nonnegative finite weights and fresh output required')
    if (args.scale_weight or args.edge_weight) and (not args.reference_npz or not args.reference_json):
        parser.error('nonzero prior requires NPZ and JSON references')
    if sha(args.checkpoint) != PARENT_SHA:
        parser.error('expected the sealed P0 before-refine checkpoint')

    from src import config
    from src.utils.common import setup_seed
    from src.utils.datasets import get_dataset
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.evaluation.run_report import source_record
    from src.flow_droid.mapping.deformation_prior import DeformationPrior
    import torch
    import diff_gaussian_rasterization._C as native
    if sha(native.__file__) != NATIVE_SHA:
        raise ValueError('unexpected native rasterizer')
    setup_seed(args.seed)
    cfg = config.load_config(str(args.source_run/'cfg.yaml')); cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device=args.device)
    options = {'refine_iterations': args.iterations, 'refine_exposure': False,
               'isotropic_weight': 0., 'refine_view_limit': 0}
    started = time.perf_counter()
    backend = load_map(args.checkpoint, args.output/'flow4d', args.device, trainable=True, overrides=options)
    gs = backend.gaussians
    if (len(gs.get_xyz) != 33519 or int(gs.dygs.sum()) != 8051 or len(gs.kf_list) != 196
            or list(backend.viewpoints) != gs.kf_list or backend.refinement_completed):
        raise ValueError('unexpected P0 before map or training camera topology')
    # Exactly the original fork ordering; reference setup is deferred until after its before evaluation.
    backend.save('fork_start.pt')
    backend.evaluate('before_refine', ground_truth=reader.poses)
    prior = None
    if args.scale_weight or args.edge_weight:
        prior = DeformationPrior.load(args.reference_npz, args.reference_json, PARENT_SHA,
                    torch.nonzero(gs.dygs).flatten(), gs.kf_list, scale_weight=args.scale_weight,
                    edge_weight=args.edge_weight, scale_scope=args.scale_scope)
        backend.deformation_prior = prior
    groups = [{'name':g.get('name'), 'lr':g['lr'],
               'requires_grad':[bool(p.requires_grad) for p in g['params']]} for g in gs.optimizer.param_groups]
    backend.color_refinement(dynamic_network='offset')
    backend.save()
    backend.evaluate('after_refine', ground_truth=reader.poses)
    if sha(args.checkpoint) != PARENT_SHA:
        raise ValueError('parent checkpoint changed')
    reference = None if prior is None else {
        'npz': str(args.reference_npz), 'npz_sha256': sha(args.reference_npz),
        'json': str(args.reference_json), 'json_sha256': sha(args.reference_json),
        'scale_supported': int(prior.values['scale_supported'].sum()),
        'dynamic_rows': len(prior.values['dynamic_row_ids']), 'edges': len(prior.values['edges']),
        'edge_available_frames': sorted(set(prior.values['edge_available_frame'].cpu().tolist())),
        'scale_scope': args.scale_scope, 'availability_mode': 'frame_gated_offline_not_causal',
        'scale_ref_semantics': 'before-map growth baseline, not independently measured scale'}
    manifest = {'status':'complete','mode':'offline fixed-map refinement fork, not SLAM resume',
        'checkpoint':source_record(args.checkpoint), 'output_checkpoint':source_record(backend.output/'flow4d_map.pt'),
        'source_config':source_record(args.source_run/'cfg.yaml'), 'seed':args.seed,
        'additional_refinement_iterations':args.iterations, 'effective_options':backend.options,
        'source_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'script_sha256':sha(__file__), 'native_path':native.__file__, 'native_sha256':sha(native.__file__),
        'optimizer_groups_at_start':groups, 'scale_weight':args.scale_weight, 'edge_weight':args.edge_weight,
        'reference':reference, 'prior_raw_loss_call_sums':prior.summary() if prior is not None else None,
        'ground_truth_usage':'evaluation only','seconds':time.perf_counter()-started,
        'peak_torch_cuda_bytes':torch.cuda.max_memory_allocated(backend.device)}
    (args.output/'refine_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
