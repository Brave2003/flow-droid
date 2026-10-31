"""Evaluation-only 439-frame spatial error partition at native resolution."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cameras', type=Path, required=True)
    parser.add_argument('--reference-metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(args.runtime_root.resolve()))
    from src.flow_droid.mapping.checkpoint import load_map
    from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
    from src.flow_droid.mapping.reference.renderer import render
    from src.flow_droid.evaluation.reconstruction import temporal_weights
    from src.flow_droid.evaluation.trajectory import validate_poses
    from src.utils.camera_utils import Camera

    native_root = Path('/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM')
    sys.path.insert(0, str(native_root))
    spec = importlib.util.spec_from_file_location('region_native_dataset', native_root/'utils/dataset.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    native_run = Path('/home/zhaoyong/code/Flow-Droid/DROID-W/Outputs/metric3d_full439_20261028/native')
    native = module.TUMDataset(None, None, yaml.safe_load((native_run/'effective_config.yaml').read_text()))
    recorded = json.loads((native_run/'before_opt/input_paths.json').read_text())
    for key, paths in (('rgb', native.color_paths), ('depth', native.depth_paths)):
        if [str(Path(x).resolve()) for x in paths] != [str(Path(x).resolve()) for x in recorded[key]]:
            raise ValueError(f'{key} source differs from native manifest')
    paper_path = Path('/tmp/flow-droid-fourier-paper439-20261028/src/flow_droid/evaluation/paper.py')
    spec = importlib.util.spec_from_file_location('src.flow_droid.evaluation.paper', paper_path)
    paper = importlib.util.module_from_spec(spec); sys.modules[spec.name] = paper; spec.loader.exec_module(paper)
    reader = paper.NativeReaderAdapter(native)
    with np.load(args.cameras) as data:
        ids, poses = data['frame_ids'], validate_poses(data['c2w'])
    if len(reader) != 439 or len(ids) != 439 or list(ids) != list(range(439)):
        raise ValueError('expected 439 ordered inputs and cameras')
    reference = json.loads(args.reference_metrics.read_text())['frames']
    if [r['frame_id'] for r in reference] != list(range(439)):
        raise ValueError('reference metrics do not cover 439 ordered frames')
    args.output.mkdir(parents=True)
    backend = load_map(args.checkpoint, args.output/'render_state', 'cuda:0')
    if backend.gaussians.nframes != 439 or not backend.refinement_completed:
        raise ValueError('expected a post-refinement 439-frame checkpoint')
    support = cv2.remap(np.ones((480,640), np.float32), native.map1x, native.map1y,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    geometric = torch.from_numpy(support >= 1-1e-6).cuda()
    border = torch.zeros((480,640), dtype=torch.bool, device='cuda')
    border[:10] = True; border[-10:] = True; border[:, :10] = True; border[:, -10:] = True
    totals = {name: {'pixels': 0, 'sse': 0.} for name in
              ('remap_missing_support', 'full_support_all_black', 'nonblack_depth_invalid',
               'nonblack_depth_valid', 'full_support_nonblack_with_zero_channel', 'border10', 'interior')}
    nodes = backend.gaussians.kf_list
    records = []
    with torch.no_grad(), torch.cuda.device(0):
        projection = projection_for_dataset(reader).cuda()
        for frame in range(439):
            _, rgb, depth, _ = reader[frame]
            rgb, depth = rgb.squeeze(0).cuda(), depth.cuda()
            w2c = torch.as_tensor(np.linalg.inv(poses[frame]), device='cuda', dtype=torch.float32)
            view = Camera(frame, rgb, depth.cpu().numpy(), w2c, projection, reader.fx, reader.fy,
                          reader.cx, reader.cy, reader.fovx, reader.fovy, reader.H_out, reader.W_out, device='cuda:0')
            view.update_RT(w2c[:3, :3], w2c[:3, 3])
            camera = backend._camera(frame, view, rgb, depth, torch.zeros_like(depth))
            left, right, weight = temporal_weights(frame, nodes)
            offset = (1-weight)*backend.gaussians._delta_xyz[left] + weight*backend.gaussians._delta_xyz[right]
            image = render(camera, backend.gaussians, backend.pipeline_params, backend.background,
                           dx=offset, ds=0, dr=0)['render'].clamp(0, 1)
            error = (image-rgb).square().sum(0)
            full_psnr = float(-10*torch.log10(error.mean()/3))
            if abs(full_psnr - reference[frame]['observed_psnr_full']) > 1e-3:
                raise ValueError(f'frame {frame}: rerender differs from retained post evaluation')
            black = (rgb == 0).all(0)
            depth_valid = torch.isfinite(depth) & (depth > 0)
            masks = {'remap_missing_support': ~geometric,
                     'full_support_all_black': geometric & black,
                     'nonblack_depth_invalid': geometric & ~black & ~depth_valid,
                     'nonblack_depth_valid': geometric & ~black & depth_valid,
                     'full_support_nonblack_with_zero_channel': geometric & ~black & (rgb == 0).any(0),
                     'border10': border, 'interior': ~border}
            frame_record = {'frame_id': frame, 'full_psnr': full_psnr, 'regions': {}}
            for name, mask in masks.items():
                count, sse = int(mask.sum()), float(error[mask].sum())
                totals[name]['pixels'] += count; totals[name]['sse'] += sse
                frame_record['regions'][name] = {'pixels': count, 'sse': sse}
            records.append(frame_record)
    full = totals['border10']['sse'] + totals['interior']['sse']
    for value in totals.values():
        value['pixel_fraction'] = value['pixels']/(439*480*640)
        value['sse_fraction'] = value['sse']/full
        value['mse_per_channel'] = value['sse']/(3*value['pixels']) if value['pixels'] else None
    report = {'frames': records, 'totals': totals, 'checkpoint_sha256': sha(args.checkpoint),
              'camera_sha256': sha(args.cameras), 'reference_metrics_sha256': sha(args.reference_metrics),
              'script_sha256': sha(Path(__file__)), 'runtime_root': str(args.runtime_root.resolve()),
              'definition': 'first four regions partition pixels; zero-channel region overlaps valid nonblack; border and interior overlap partition',
              'geometric_support': 'bilinear remap of unit image has full support >= 1-1e-6'}
    (args.output/'regions.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
