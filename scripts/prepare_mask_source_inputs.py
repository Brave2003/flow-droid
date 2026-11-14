"""Prepare immutable offline replay observations and YOLO masks for a mask-source study.

Run from the project root with local RAFT and YOLOv9e-seg weights. This uses
saved estimated poses, not ground-truth poses, and is not an online replay.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def select_observation_ids(mapping_ids, keyframe_ids, count, limit=None):
    from src.flow_droid.evaluation.trajectory import frame_ids
    nodes = frame_ids(mapping_ids)
    keys = frame_ids(keyframe_ids)
    if (not len(nodes) or not len(keys) or (nodes >= count).any()
            or (keys >= count).any() or np.any(np.diff(nodes) <= 0)
            or np.any(np.diff(keys) <= 0) or nodes[0] < keys[0]):
        raise ValueError('mapping nodes and uncertainty keyframes must be ordered, in range, and have past U')
    if limit is not None:
        if limit < 1:
            raise ValueError('max observations must be positive')
        nodes = nodes[:limit]
    return nodes.tolist()


def union_instance_masks(masks, classes, selected, shape):
    if masks is None:
        return np.zeros(shape, dtype=bool)
    masks = torch.as_tensor(masks)
    classes = torch.as_tensor(classes, device=masks.device)
    if masks.ndim != 3 or classes.ndim != 1 or len(classes) != len(masks):
        raise ValueError('YOLO instance masks and class IDs do not match')
    chosen = torch.zeros(len(classes), dtype=torch.bool, device=masks.device)
    for class_id in selected:
        chosen |= classes == class_id
    if not chosen.any():
        return np.zeros(shape, dtype=bool)
    masks = F.interpolate(masks[chosen, None].float(), size=shape, mode='nearest')[:, 0]
    return (masks > 0.5).any(dim=0).cpu().numpy()


def main():
    from src import config
    from src.utils.datasets import get_dataset
    from src.flow_droid.evaluation.run_report import load_registered_tum, source_record
    from src.flow_droid.mapping.observations import warp_uncertainty
    from src.flow_droid.mapping.u2d_flow import FlowEstimator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--yolo-weights', type=Path, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--yolo-confidence', type=float, default=.25)
    parser.add_argument('--yolo-classes', type=int, nargs='+', default=[0])
    parser.add_argument('--max-observations', type=int)
    parser.add_argument('--raft-weights', type=Path, default=Path('pretrained/raft-things.pth'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a fresh directory')
    if not args.yolo_weights.is_file() or not args.raft_weights.is_file():
        parser.error('YOLO and RAFT weights must be existing local files; downloads are not allowed')
    if not 0 < args.yolo_confidence <= 1 or any(c < 0 for c in args.yolo_classes):
        parser.error('invalid YOLO confidence or class IDs')

    from ultralytics import YOLO, __version__ as ultralytics_version

    source = args.source_run
    cfg_path = source / 'cfg.yaml'
    video_path = source / 'video.npz'
    trajectory = source / 'traj/est_poses_full.txt'
    metadata_path = source / 'flow4d/final_refine_manifest.json'
    metadata = json.loads(metadata_path.read_text())
    cfg = config.load_config(str(cfg_path))
    cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device=args.device,
                         rectify_depth=cfg.get('mapping', {}).get('flow4d', {}).get('rectify_depth'))
    with np.load(video_path, allow_pickle=False) as video:
        keyframes = video['timestamps'].copy()
        uncertainties = video['uncertainties'].copy()
    if len(keyframes) != len(uncertainties):
        raise ValueError('source keyframe and uncertainty counts differ')
    nodes = select_observation_ids(metadata['training_frame_ids'], keyframes, len(reader), args.max_observations)
    keyframes = keyframes.astype(np.int64)
    pose_ids, poses = load_registered_tum(trajectory, index_column=True)
    if len(set(pose_ids.tolist())) != len(pose_ids):
        raise ValueError('source trajectory contains duplicate frame IDs')
    lookup = dict(zip(pose_ids.tolist(), poses))
    if not set(nodes).issubset(lookup):
        raise ValueError('source estimated trajectory does not cover mapping nodes')

    args.output.mkdir(parents=True, exist_ok=False)
    cache = args.output / 'yolo_masks'
    cache.mkdir()
    config.save_config(cfg, str(args.output / 'cfg.yaml'))
    started = time.perf_counter()
    flow = None
    model = YOLO(str(args.yolo_weights.resolve()), task='segment')
    values, sources, images, masks = [], [], [], []
    calls = 0
    for frame in nodes:
        index = int(np.searchsorted(keyframes, frame, side='right') - 1)
        past = int(keyframes[index])
        _, rgb, _, _ = reader[frame]
        image = rgb.squeeze(0)
        if frame != past:
            if flow is None:
                flow = FlowEstimator(str(args.raft_weights), args.device, scale=1., iterations=20)
            _, previous, _, _ = reader[past]
            displacement = flow(image, previous.squeeze(0))
            calls += 1
        else:
            displacement = torch.zeros(2, reader.H_out, reader.W_out, device=args.device)
        u = torch.as_tensor(uncertainties[index], device=args.device)
        values.append(warp_uncertainty(u, displacement, preserve_unknown=True).cpu().numpy())
        sources.append(past)
        results = model.predict(source=image.unsqueeze(0), classes=args.yolo_classes,
                                conf=args.yolo_confidence, retina_masks=True, save=False,
                                stream=False, show=False, verbose=False, device=args.device)
        if len(results) != 1:
            raise ValueError('YOLO did not return exactly one result per reader image')
        result = results[0]
        if result.masks is None:
            if result.boxes is not None and len(result.boxes):
                raise ValueError('YOLO detections have no segmentation masks')
            dynamic = union_instance_masks(None, None, args.yolo_classes, (reader.H_out, reader.W_out))
        else:
            if result.boxes is None:
                raise ValueError('YOLO masks have no detection classes')
            dynamic = union_instance_masks(result.masks.data, result.boxes.cls, args.yolo_classes,
                                           (reader.H_out, reader.W_out))
        mask_path = cache / f'{frame}.npz'
        np.savez_compressed(mask_path, dynamic=dynamic)
        masks.append(source_record(mask_path))
        images.append(source_record(reader.color_paths[frame]))

    np.savez_compressed(args.output / 'video.npz', timestamps=np.asarray(nodes, dtype=np.int64),
                        poses=np.stack([lookup[f] for f in nodes]), uncertainties=np.stack(values))
    common = {'frame_ids': nodes, 'time_horizon_frames': len(reader),
              'source_config': source_record(cfg_path), 'source_video': source_record(video_path),
              'source_trajectory': source_record(trajectory), 'source_map_metadata': source_record(metadata_path),
              'input_images': images,
              'uncertainty_keyframe_images': {str(f): source_record(reader.color_paths[f])
                                              for f in sorted(set(sources))},
              'script': source_record(__file__)}
    yolo = {'model': 'Ultralytics segmentation; requested YOLOv9e-seg',
            'weights': source_record(args.yolo_weights),
            'ultralytics_version': ultralytics_version, 'confidence': args.yolo_confidence,
            'classes': args.yolo_classes, 'input': 'RGB dataset reader tensor in [0,1]',
            'retina_masks': True, 'resize': 'nearest to reader resolution',
            'dynamic': 'union of selected detected instance masks; empty when no detections',
            'image_shape': [reader.H_out, reader.W_out]}
    cache_manifest = {**common, **yolo, 'masks': masks}
    (cache / 'manifest.json').write_text(json.dumps(cache_manifest, indent=2, allow_nan=False) + '\n')
    manifest = {**common, 'mode': 'offline final estimated DROID poses; not causal online mapping',
                'observation_selection': 'source final refinement training_frame_ids',
                'max_observations': args.max_observations, 'uncertainty_source_frame_ids': sources,
                'uncertainty': 'recomputed offline U: source keyframe U resized to reader resolution; current-to-past RAFT warp for other nodes; invalid warp is unknown; not identical to original online birth U',
                'raft_weights': source_record(args.raft_weights), 'raft_calls': calls,
                'yolo': yolo, 'output_video': source_record(args.output / 'video.npz'),
                'output_config': source_record(args.output / 'cfg.yaml'),
                'yolo_manifest': source_record(cache / 'manifest.json'),
                'ground_truth_usage': 'none', 'seconds': time.perf_counter() - started}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
