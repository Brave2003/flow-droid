"""Re-evaluate native TUM or BONN exports on Flow-Droid's configured grid.

This is post-processing of native-grid renderings, not a new render at the
lower resolution. It does not change any running method or its evaluator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from metrics import psnr_pair


def _transform(rendered, target, depth, size, edge):
    rendered = np.asarray(rendered)
    target = np.asarray(target)
    depth = np.asarray(depth)
    if rendered.shape != (480, 640, 3) or target.shape != rendered.shape or depth.shape != (480, 640):
        raise ValueError('expected native 640x480 RGB and registered depth')
    if not np.isfinite(rendered).all() or not np.isfinite(target).all():
        raise ValueError('non-finite RGB')
    if rendered.min() < 0 or rendered.max() > 1 or target.min() < 0 or target.max() > 1:
        raise ValueError('RGB must be normalized to [0, 1]')
    target_255 = target * 255
    if np.max(np.abs(target_255 - np.rint(target_255))) > 0.001:
        raise ValueError('target is not native 8-bit RGB; reader equivalence not established')
    target_u8 = np.rint(target_255).astype(np.uint8)
    crop = slice(edge, -edge) if edge else slice(None)
    render_out = cv2.resize(rendered.astype(np.float32, copy=False), size, interpolation=cv2.INTER_LINEAR)[crop, crop]
    target_out = cv2.resize(target_u8, size, interpolation=cv2.INTER_LINEAR)[crop, crop].astype(np.float32) / 255
    depth_out = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)[crop, crop]
    return render_out, target_out, depth_out


def transform_tum(rendered, target, depth):
    return _transform(rendered, target, depth, (528, 400), 8)


def transform_bonn(rendered, target, depth):
    return _transform(rendered, target, depth, (512, 384), 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--dataset', choices=('tum', 'bonn'), default='tum')
    args = p.parse_args()
    started = time.perf_counter()
    cv2.setNumThreads(1)
    root = args.export.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    frames = manifest['frames']
    if len(frames) != manifest['frame_count'] or [x['frame_id'] for x in frames] != list(range(len(frames))):
        raise ValueError('export does not cover every selected input frame in order')
    distorted = any(float(x) != 0 for x in (manifest.get('distortion_coefficients') or []))
    if args.dataset == 'tum' and distorted:
        raise ValueError('TUM path expects undistorted images')
    if args.dataset == 'bonn' and (not distorted or manifest.get('depth_alignment_verified') is not True):
        raise ValueError('BONN path requires explicitly verified registered-depth rectification')
    transform = transform_tum if args.dataset == 'tum' else transform_bonn
    rows = []
    for frame in frames:
        paths = [(root / frame[k]).resolve() for k in ('rendered_rgb', 'gt_rgb', 'gt_depth_m')]
        if any(not x.is_relative_to(root) for x in paths):
            raise ValueError('export path is outside export directory')
        rgb = transform(*(np.load(x, allow_pickle=False) for x in paths))
        valid, full = psnr_pair(*rgb)
        rows.append({'frame_id': frame['frame_id'], 'rgb_timestamp': frame.get('rgb_timestamp'),
                     'psnr_valid': valid, 'psnr_full': full})
    valid = [r['psnr_valid'] for r in rows if r['psnr_valid'] is not None]
    result = {'frame_count': len(rows), 'valid_psnr_frame_count': len(valid),
              'source_manifest_sha256': hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest(),
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'metric_code_sha256': hashlib.sha256(Path(__file__).with_name('metrics.py').read_bytes()).hexdigest(),
              'evaluation_wall_seconds': time.perf_counter() - started,
              'mean': {'psnr_valid_db': float(np.mean(valid)) if valid else None,
                       'psnr_full_db': float(np.mean([r['psnr_full'] for r in rows]))},
              'protocol': {'grid': ('Flow-Droid TUM 512x384: resize 528x400 then crop 8 pixels per edge'
                                    if args.dataset == 'tum' else 'Flow-Droid BONN 512x384: resize without crop'),
                           'target': 'uint8 OpenCV INTER_LINEAR; normalize after resize',
                           'render': 'float OpenCV INTER_LINEAR; post-resized from native renderer, not re-rendered',
                           'depth': ('nearest resize/crop, TUM distortion rejected' if args.dataset == 'tum'
                                     else 'verified rectified registered depth, nearest resize, no crop'),
                           'valid_mask': 'finite positive depth and positive reference RGB channels',
                           'full_mask': 'all pixels and channels', 'aggregation': 'mean per-frame dB'},
              'frames': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'output': str(args.output), 'frame_count': len(rows), 'mean': result['mean']}, indent=2))


if __name__ == '__main__':
    main()
