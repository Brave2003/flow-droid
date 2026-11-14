#!/usr/bin/env python3
"""Prepare per-reader-frame YOLO masks, retaining verified historical masks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/brave/code/flow-droid-tools/mask-source-study-assets/python')
from src import config
from src.utils.datasets import get_dataset
from scripts.prepare_mask_source_inputs import union_instance_masks
from ultralytics import YOLO, __version__ as ultralytics_version

EXPECTED_WEIGHTS = 'd7803f5946df2897c1746658bdc46c61c2de1a740ce740804f7099c8abbe660e'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(args):
    started = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(f'output already exists: {args.output}')
    if digest(args.weights) != EXPECTED_WEIGHTS or ultralytics_version != '8.3.237':
        raise ValueError('YOLO weights or Ultralytics version differ from fixed-input study')
    old = json.loads((args.old_cache / 'manifest.json').read_text())
    if (old['weights']['sha256'] != EXPECTED_WEIGHTS or old['ultralytics_version'] != ultralytics_version
            or old['confidence'] != .25 or old['classes'] != [0] or not old['retina_masks']):
        raise ValueError('existing cache has a different YOLO protocol')
    old_ids, old_masks, old_images = old['frame_ids'], old['masks'], old['input_images']
    if len(old_ids) != len(old_masks) or len(old_ids) != len(old_images) or len(set(old_ids)) != len(old_ids):
        raise ValueError('existing cache has incomplete or duplicate provenance')
    existing = {int(i): (mask, image) for i, mask, image in zip(old_ids, old_masks, old_images)}
    cfg = config.load_config(str(args.config))
    cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device=args.device,
                         rectify_depth=cfg.get('mapping', {}).get('flow4d', {}).get('rectify_depth'))
    shape = (reader.H_out, reader.W_out)
    if old['image_shape'] != list(shape):
        raise ValueError('existing mask and current reader resolutions differ')
    total = len(reader) if args.limit is None else min(args.limit, len(reader))
    if total < 1:
        raise ValueError('no input frames')
    args.output.mkdir(parents=True)
    model = None
    entries = []
    inference_seconds = 0.0
    reused = 0
    for frame in range(total):
        path = args.output / f'{frame}.npz'
        image_path = Path(reader.color_paths[frame])
        image_sha = digest(image_path)
        if frame in existing:
            old_mask, old_image = existing[frame]
            prior = Path(old_mask['path'])
            if digest(prior) != old_mask['sha256'] or image_sha != old_image['sha256']:
                raise ValueError(f'archived mask or source image changed for frame {frame}')
            shutil.copyfile(prior, path)
            reused += 1
            provenance = 'verified_existing'
        else:
            if model is None:
                model = YOLO(str(args.weights.resolve()), task='segment')
            _, rgb, _, _ = reader[frame]
            t0 = time.perf_counter()
            results = model.predict(source=rgb.squeeze(0).unsqueeze(0), classes=[0], conf=.25,
                                    retina_masks=True, save=False, stream=False, show=False,
                                    verbose=False, device=args.device)
            if len(results) != 1:
                raise ValueError(f'YOLO returned {len(results)} results for frame {frame}')
            result = results[0]
            if result.masks is None:
                if result.boxes is not None and len(result.boxes):
                    raise ValueError(f'detections without segmentation masks at frame {frame}')
                dynamic = union_instance_masks(None, None, [0], shape)
            else:
                if result.boxes is None:
                    raise ValueError(f'segmentation masks without classes at frame {frame}')
                dynamic = union_instance_masks(result.masks.data, result.boxes.cls, [0], shape)
            if dynamic.dtype != np.bool_ or dynamic.shape != shape:
                raise ValueError(f'invalid predicted mask at frame {frame}')
            np.savez_compressed(path, dynamic=dynamic)
            inference_seconds += time.perf_counter() - t0
            provenance = 'new_inference'
        with np.load(path, allow_pickle=False) as saved:
            dynamic = saved['dynamic']
            if dynamic.dtype != np.bool_ or dynamic.shape != shape:
                raise ValueError(f'invalid saved mask at frame {frame}')
        entries.append({'frame': frame, 'image_sha256': image_sha, 'mask_sha256': digest(path),
                        'origin': provenance})
        if frame % 100 == 0 or frame + 1 == total:
            print(f'MASKS {frame + 1}/{total} reused={reused}', flush=True)
    manifest = {'status': 'complete', 'scene': cfg['scene'], 'frame_count': total,
                'frame_ids': list(range(total)), 'shape': list(shape), 'weights_sha256': EXPECTED_WEIGHTS,
                'config_sha256': digest(args.config), 'old_manifest_sha256': digest(args.old_cache / 'manifest.json'),
                'ultralytics_version': ultralytics_version, 'confidence': .25, 'classes': [0],
                'retina_masks': True, 'resize': 'nearest', 'reused': reused, 'inferred': total - reused,
                'inference_wall_seconds': inference_seconds, 'preparation_wall_seconds': time.perf_counter() - started,
                'masks': entries}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: manifest[k] for k in ('status', 'scene', 'frame_count', 'reused', 'inferred',
                                               'preparation_wall_seconds')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--old-cache', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int)
    prepare(parser.parse_args())
