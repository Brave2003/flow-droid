#!/usr/bin/env python3
"""Score saved baseline frame exports using the manuscript's common image grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import lpips

EVALUATOR = Path('/home/brave/code/baselines-reval/evaluator')
SOURCE = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111/source')
sys.path.insert(0, str(EVALUATOR))
sys.path.insert(0, str(SOURCE))
from common_grid import transform_bonn, transform_tum
from metrics import psnr_pair
from src.flow_droid.mapping.reference.loss_utils import ssim


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dependency_hashes():
    package = Path(lpips.__file__).resolve().parent
    return {
        'evaluator_sha256': sha(__file__),
        'common_grid_sha256': sha(EVALUATOR / 'common_grid.py'),
        'psnr_source_sha256': sha(EVALUATOR / 'metrics.py'),
        'ssim_source_sha256': sha(SOURCE / 'src/flow_droid/mapping/reference/loss_utils.py'),
        'alexnet_sha256': sha(Path(torch.hub.get_dir()) / 'checkpoints' / 'alexnet-owt-7be5be79.pth'),
        'lpips_source_sha256': sha(package / 'lpips.py'),
        'lpips_calibration_sha256': sha(package / 'weights' / 'v0.1' / 'alex.pth'),
    }


def load_manifest(record):
    manifest_path = Path(record['manifest']).resolve()
    manifest = json.loads(manifest_path.read_text())
    frames = manifest['frames']
    if len(frames) != record['frames'] or manifest['frame_count'] != len(frames):
        raise ValueError(f'incomplete frame count: {manifest_path}')
    if [x['frame_id'] for x in frames] != list(range(len(frames))):
        raise ValueError(f'unordered or duplicate frames: {manifest_path}')
    distorted = any(float(x) != 0 for x in (manifest.get('distortion_coefficients') or []))
    if record['dataset'] == 'TUM' and distorted:
        raise ValueError(f'TUM export not undistorted: {manifest_path}')
    if record['dataset'] == 'BONN' and (not distorted or manifest.get('depth_alignment_verified') is not True):
        raise ValueError(f'BONN depth alignment not verified: {manifest_path}')
    return manifest_path.parent, manifest_path, frames


def verify_common_frame_order(records):
    by_scene = {}
    for record in records:
        _, _, frames = load_manifest(record)
        times = [float(x['rgb_timestamp']) for x in frames]
        key = (record['dataset'], record['sequence'])
        if key in by_scene:
            ref = by_scene[key]
            if len(times) != len(ref) or any(abs(a-b) > 1e-6 for a, b in zip(times, ref)):
                raise ValueError(f'RGB timestamp mismatch in {key}, {record["method"]}')
        else:
            by_scene[key] = times
    return len(by_scene)


def score(record, destination, device, model, batch_size, dependencies):
    root, manifest_path, frames = load_manifest(record)
    manifest_sha = sha(manifest_path)
    if destination.exists():
        existing = json.loads(destination.read_text())
        if (existing.get('status') == 'complete' and
                existing.get('source_manifest_sha256') == manifest_sha and
                existing.get('frame_count') == len(frames) and
                all(existing.get(k) == v for k, v in dependencies.items()) and
                all(existing.get(k) == record[k] for k in ('dataset', 'method', 'sequence'))):
            print('SKIP_COMPLETED', destination, flush=True)
            return
        raise FileExistsError(f'existing result differs: {destination}')
    transform = transform_tum if record['dataset'] == 'TUM' else transform_bonn
    start = time.perf_counter()
    rows, inputs, targets = [], [], []

    def flush():
        if not inputs:
            return
        a = torch.from_numpy(np.stack(inputs)).to(device)
        b = torch.from_numpy(np.stack(targets)).to(device)
        with torch.no_grad():
            similarities = ssim(a, b, size_average=False).cpu().tolist()
            distances = model(a * 2 - 1, b * 2 - 1).reshape(-1).cpu().tolist()
        for row, sim, distance in zip(rows[-len(inputs):], similarities, distances):
            if not np.isfinite(sim) or not np.isfinite(distance):
                raise ValueError('non-finite SSIM or LPIPS')
            row.update(ssim=float(sim), lpips=float(distance))
        inputs.clear()
        targets.clear()

    for frame in frames:
        paths = [(root / frame[k]).resolve() for k in ('rendered_rgb', 'gt_rgb', 'gt_depth_m')]
        if any(not path.is_relative_to(root) for path in paths):
            raise ValueError('manifest references data outside its export')
        image, truth, depth = transform(*(np.load(path, allow_pickle=False) for path in paths))
        valid, full = psnr_pair(image, truth, depth)
        rows.append({'frame_id': frame['frame_id'], 'rgb_timestamp': frame['rgb_timestamp'],
                     'psnr_valid': valid, 'psnr_full': full})
        inputs.append(np.ascontiguousarray(image.transpose(2, 0, 1)))
        targets.append(np.ascontiguousarray(truth.transpose(2, 0, 1)))
        if len(inputs) == batch_size:
            flush()
        if (frame['frame_id'] + 1) % 100 == 0:
            print('FRAMES', record['method'], record['sequence'], frame['frame_id'] + 1,
                  '/', len(frames), flush=True)
    flush()
    valid = [x['psnr_valid'] for x in rows if x['psnr_valid'] is not None]
    means = {'psnr_valid': float(np.mean(valid)), 'psnr_full': float(np.mean([x['psnr_full'] for x in rows])),
             'ssim': float(np.mean([x['ssim'] for x in rows])), 'lpips': float(np.mean([x['lpips'] for x in rows]))}
    if (abs(means['psnr_valid'] - record['expected_valid_psnr']) > 1e-5 or
            abs(means['psnr_full'] - record['expected_full_psnr']) > 1e-5):
        raise ValueError(f'common-grid PSNR differs from recorded baseline: {record} {means}')
    output = {'status': 'complete', 'method': record['method'], 'dataset': record['dataset'],
              'sequence': record['sequence'], 'frame_count': len(rows), 'mean': means, 'frames': rows,
              'source_manifest': str(manifest_path), 'source_manifest_sha256': manifest_sha,
              **dependencies,
              'protocol': 'all frames; native render resized to 512x384; full-image SSIM and AlexNet LPIPS',
              'wall_seconds': time.perf_counter() - start, 'device': str(device),
              'physical_cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')
    print('COMPLETE', record['method'], record['dataset'], record['sequence'], json.dumps(means), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--only', help='method:dataset:sequence')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    records = json.loads(args.inputs.read_text())['records']
    scenes = verify_common_frame_order(records)
    print('CHECKED_FRAME_ORDER', scenes, 'scenes,', len(records), 'exports', flush=True)
    if args.only:
        records = [x for x in records if ':'.join((x['method'], x['dataset'], x['sequence'])) == args.only]
        if len(records) != 1:
            raise ValueError('--only must identify exactly one export')
    dependencies = dependency_hashes()
    device = torch.device(args.device)
    model = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
    for record in records:
        filename = f"{record['dataset']}-{record['method']}-{record['sequence']}.json"
        score(record, args.output / filename, device, model, args.batch_size, dependencies)


if __name__ == '__main__':
    main()
