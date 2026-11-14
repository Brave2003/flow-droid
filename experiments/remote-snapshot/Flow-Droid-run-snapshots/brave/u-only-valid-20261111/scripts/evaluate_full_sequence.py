"""Evaluate every input frame from a saved Flow4D map without optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRIC_KEYS = ('psnr_raw', 'psnr_observed', 'psnr_raw_full', 'psnr_observed_full',
               'ssim_raw', 'ssim_observed', 'depth_l1_raw', 'depth_l1_expected',
               'opacity_mean_full', 'opacity_mean_valid_depth', 'opacity_ge_0_5')


def normalize_frame_ids(values, *, name='frame IDs'):
    ids = np.asarray(values)
    if (ids.ndim != 1 or not np.isfinite(ids).all() or (ids < 0).any()
            or not np.equal(ids, np.floor(ids)).all()):
        raise ValueError(f'{name} must be finite non-negative integers')
    ids = ids.astype(np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f'{name} must not contain duplicates')
    return ids


def require_frame_ids_in_range(frame_count, values, *, name='frame IDs'):
    ids = normalize_frame_ids(values, name=name)
    if (ids >= frame_count).any():
        raise ValueError(f'{name} must be within reader range [0, {frame_count})')
    return ids.tolist()


def require_complete_frame_ids(frame_count, values, *, name='frame IDs'):
    ids = normalize_frame_ids(values, name=name)
    expected = np.arange(frame_count, dtype=np.int64)
    if not np.array_equal(np.sort(ids), expected):
        raise ValueError(f'{name} must cover reader frames exactly once')
    return expected.tolist()


def aggregate_metrics(records, keys=METRIC_KEYS):
    result = {}
    for key in keys:
        values = [float(row[key]) for row in records
                  if row.get(key) is not None and np.isfinite(row[key])]
        result[key] = sum(values) / len(values) if values else None
    return result


def finite_metric(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def pose_lookup_for_frames(frame_count, pose_ids, poses):
    from src.flow_droid.evaluation.trajectory import validate_poses
    frame_ids = require_complete_frame_ids(frame_count, pose_ids, name='pose source frame IDs')
    poses = validate_poses(poses)
    if len(pose_ids) != len(poses):
        raise ValueError('pose IDs and camera matrices must have equal lengths')
    return frame_ids, {int(frame): pose for frame, pose in zip(pose_ids, poses)}


def selection_description(frame_count, selected_frame_ids):
    complete = len(selected_frame_ids) == frame_count
    return ('all input frames' if complete else 'selected input frames') + (
        ', including any training nodes; no optimization or fitting'), ('mean_all' if complete else 'mean_selected')


def summarize_metrics(records, lpips_available):
    keys = METRIC_KEYS + (('lpips_raw', 'lpips_observed') if lpips_available else ())
    return aggregate_metrics(records, keys), aggregate_metrics(
        [row for row in records if not row['training']], keys)


def common_nontraining(frame_count, node_lists):
    """Return the complement of the union of all supplied training nodes."""
    union = set().union(*(set(require_frame_ids_in_range(frame_count, nodes,
                                                        name='training frame IDs'))
                          for nodes in node_lists))
    return sorted(set(range(frame_count)) - union)


def main():
    from src import config
    from src.utils.datasets import get_dataset
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
    from src.flow_droid.mapping.photometric import observed_image, masked_psnr
    from src.flow_droid.evaluation.run_report import load_registered_tum
    from src.flow_droid.evaluation.reconstruction import temporal_weights
    from src.flow_droid.mapping.reference.loss_utils import ssim
    from src.flow_droid.mapping.u2d_geometry import tcw
    from src.utils.camera_utils import Camera
    from src.flow_droid.mapping.reference.renderer import render

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--frame-ids', type=Path,
                        help='JSON list of selected reader frame IDs')
    parser.add_argument('--pose-source', choices=('source', 'map'), default='source',
                        help='use the source trajectory for every frame, or optimized map poses for nodes')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output must be fresh')
    cfg = config.load_config(str(args.source_run / 'cfg.yaml'))
    cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device=args.device, rectify_depth=True)
    frame_count = len(reader)
    pose_ids, poses = load_registered_tum(args.source_run / 'traj' / 'est_poses_full.txt', index_column=True)
    frame_ids, pose_lookup = pose_lookup_for_frames(frame_count, pose_ids, poses)
    selected_frame_ids = frame_ids
    if args.frame_ids:
        requested = json.loads(args.frame_ids.read_text())
        if isinstance(requested, dict):
            requested = requested.get('frame_ids')
        selected_frame_ids = require_frame_ids_in_range(frame_count, requested, name='--frame-ids')
    backend = load_map(args.checkpoint, args.output / 'render_state', args.device)
    if backend.gaussians.nframes != len(reader):
        raise ValueError('checkpoint time horizon differs from input sequence')
    projection = projection_for_dataset(reader).to(args.device)
    nodes = require_frame_ids_in_range(frame_count, backend.gaussians.kf_list,
                                       name='training frame IDs')
    if not nodes:
        raise ValueError('checkpoint must contain at least one training frame')
    if args.pose_source == 'map':
        for frame in nodes:
            pose_lookup[int(frame)] = torch.linalg.inv(tcw(backend.viewpoints[int(frame)], backend.device)).detach().cpu().numpy()
    lpips_model = None
    lpips_status = 'not available'
    try:
        import lpips
        cache = Path(torch.hub.get_dir()) / 'checkpoints' / 'alexnet-owt-7be5be79.pth'
        if not cache.exists():
            raise FileNotFoundError(f'AlexNet weights missing: {cache}')
        lpips_model = lpips.LPIPS(net='alex', verbose=False).to(args.device).eval()
        lpips_status = 'alexnet, full image'
    except (ImportError, OSError, RuntimeError) as exc:
        lpips_status = f'unavailable: {type(exc).__name__}: {exc}'
    records = []
    with torch.no_grad(), torch.cuda.device(backend.device):
        for frame in selected_frame_ids:
            _, rgb, depth, _ = reader[frame]
            rgb, depth = rgb.squeeze(0).to(backend.device), depth.to(backend.device)
            w2c = torch.as_tensor(np.linalg.inv(pose_lookup[frame]), device=backend.device, dtype=torch.float32)
            view = Camera(frame, rgb, depth.cpu().numpy(), w2c, projection,
                          reader.fx, reader.fy, reader.cx, reader.cy, reader.fovx, reader.fovy,
                          reader.H_out, reader.W_out, device=backend.device)
            view.update_RT(w2c[:3, :3], w2c[:3, 3])
            camera = backend._camera(frame, view, rgb, depth, torch.zeros_like(depth), temporary=True)
            left, right, weight = temporal_weights(frame, nodes)
            a, b = backend.viewpoints[nodes[left]], backend.viewpoints[nodes[right]]
            camera.exposure_a = (1-weight)*a.exposure_a + weight*b.exposure_a
            camera.exposure_b = (1-weight)*a.exposure_b + weight*b.exposure_b
            offset = (1-weight)*backend.gaussians._delta_xyz[left] + weight*backend.gaussians._delta_xyz[right]
            package = render(camera, backend.gaussians, backend.pipeline_params, backend.background,
                             dx=offset, ds=0, dr=0)
            raw = package['render'].clamp(0, 1)
            observed = observed_image(package['render'], camera,
                                       refined=backend.refinement_completed,
                                       refine_exposure=backend.refine_exposure).clamp(0, 1)
            valid = torch.isfinite(depth) & (depth > 0)
            mask = (rgb > 0) & valid[None]
            expected = package['depth'][0] / package['opacity'][0].clamp_min(1e-6)
            records.append({'frame_id': frame, 'training': frame in nodes,
                            'psnr_raw': finite_metric(masked_psnr(raw, rgb, mask)),
                            'psnr_observed': finite_metric(masked_psnr(observed, rgb, mask)),
                            'psnr_raw_full': finite_metric(masked_psnr(raw, rgb)),
                            'psnr_observed_full': finite_metric(masked_psnr(observed, rgb)),
                            'ssim_raw': finite_metric(ssim(raw, rgb)),
                            'ssim_observed': finite_metric(ssim(observed, rgb)),
                            'lpips_raw': finite_metric(lpips_model(raw[None]*2-1, rgb[None]*2-1).item()) if lpips_model else None,
                            'lpips_observed': finite_metric(lpips_model(observed[None]*2-1, rgb[None]*2-1).item()) if lpips_model else None,
                            'depth_l1_raw': (finite_metric((package['depth'][0][valid]-depth[valid]).abs().mean())
                                             if bool(valid.any()) else None),
                            'depth_l1_expected': (finite_metric((expected[valid]-depth[valid]).abs().mean())
                                                  if bool(valid.any()) else None),
                            'opacity_mean_full': finite_metric(package['opacity'][0].mean()),
                            'opacity_mean_valid_depth': (finite_metric(package['opacity'][0][valid].mean())
                                                         if bool(valid.any()) else None),
                            'opacity_ge_0_5': (finite_metric((package['opacity'][0][valid] >= .5).float().mean())
                                               if bool(valid.any()) else None)})
    mean, common = summarize_metrics(records, lpips_model is not None)
    nontraining = [row for row in records if not row['training']]
    def sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    protocol, mean_key = selection_description(frame_count, selected_frame_ids)
    report = {'protocol': protocol,
              'pose_source': args.pose_source,
              'hashes': {'checkpoint': sha256(args.checkpoint),
                         'effective_config': sha256(args.source_run / 'cfg.yaml'),
                         'trajectory': sha256(args.source_run / 'traj' / 'est_poses_full.txt'),
                         'evaluator': sha256(Path(__file__))},
              'frames': records, mean_key: mean, 'mean_nontraining': common,
              'training_frame_ids': nodes,
              'nontraining_frame_ids': [row['frame_id'] for row in nontraining],
              'evaluated_frame_ids': selected_frame_ids, 'frame_count': frame_count,
              'metric_masks': {'psnr_raw': 'RGB positive and valid depth, per channel',
                               'psnr_observed': 'RGB positive and valid depth, per channel',
                               'psnr_raw_full': 'all RGB channels and pixels',
                               'psnr_observed_full': 'all RGB channels and pixels',
                               'ssim_raw': 'full image', 'ssim_observed': 'full image',
                               'depth_l1_raw': 'valid depth', 'depth_l1_expected': 'valid depth',
                               'opacity_ge_0_5': 'valid depth'},
              'lpips': lpips_status}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({mean_key: mean, 'mean_nontraining': common}, indent=2))


if __name__ == '__main__':
    main()

