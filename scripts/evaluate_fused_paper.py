"""Zero-optimization Flow4D metric semantics on the native RGB-D reader."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import numpy as np
    import torch
    import torchmetrics
    import torchvision
    import yaml
    from torchmetrics.functional.image import lpips as lpips_functional
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    paper_path = Path('/tmp/flow-droid-fourier-paper439-20261028/src/flow_droid/evaluation/paper.py')
    spec = importlib.util.spec_from_file_location('src.flow_droid.evaluation.paper', paper_path)
    paper_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = paper_module
    spec.loader.exec_module(paper_module)
    from src.flow_droid.evaluation.paper import (NativeReaderAdapter, evaluate_paper,
        sha256_file, validate_camera_provenance)
    from src.flow_droid.mapping.checkpoint import load_map

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--native-run', type=Path, required=True, help='Completed native run; supplies effective config and input paths')
    parser.add_argument('--reference-root', type=Path, required=True, help='Read-only Flow4DGS-SLAM source')
    parser.add_argument('--trajectory-npz', type=Path, required=True)
    parser.add_argument('--camera-provenance', type=Path, required=True)
    parser.add_argument('--common-frame-ids', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('choose a fresh output directory')
    provenance = validate_camera_provenance(args.trajectory_npz, args.camera_provenance)
    cfg_path = args.native_run / 'effective_config.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    source = args.reference_root.resolve()
    source_dataset = source / 'utils/dataset.py'
    # Import the actual reference parser/calibration without invoking segmentation.
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location('flow4d_native_dataset_for_evaluation', source_dataset)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    native = module.TUMDataset(None, None, cfg)
    if native.yolo_model is not None:
        raise ValueError('reference reader unexpectedly initialized a segmentation model')
    reader = NativeReaderAdapter(native)
    recorded = json.loads((args.native_run / 'before_opt/input_paths.json').read_text())
    for label, actual in [('rgb', native.color_paths), ('depth', native.depth_paths)]:
        if [str(Path(p).resolve()) for p in actual] != [str(Path(p).resolve()) for p in recorded[label]]:
            raise ValueError(f'{label} input paths differ from completed native run')
    if (reader.H_out, reader.W_out) != (480, 640):
        raise ValueError('expected native 640x480 evaluation calibration')
    weight = Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth'
    linear_weight = Path(lpips_functional.__file__).parent / 'lpips_models/alex.pth'
    if not weight.is_file() or not linear_weight.is_file():
        raise FileNotFoundError('cached AlexNet and LPIPS linear weights are required; no download')
    lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(args.device).eval()
    with np.load(args.trajectory_npz) as data:
        ids, poses = data['frame_ids'], data['c2w']
    selected = json.loads(args.common_frame_ids.read_text())
    started = time.perf_counter()
    backend = load_map(args.checkpoint, args.output / 'render_state', args.device)
    if backend.gaussians.nframes != len(reader):
        parser.error('checkpoint time horizon must match the native reader')
    report = evaluate_paper(backend, reader, ids, poses, args.output, lpips, selected,
                            save_images=args.save_images)
    source_paths = [Path(__file__), paper_path,
                    Path('src/flow_droid/evaluation/reconstruction.py'),
                    Path('src/flow_droid/mapping/photometric.py'),
                    Path('src/flow_droid/mapping/checkpoint.py'),
                    Path('src/flow_droid/mapping/reference/loss_utils.py'), source_dataset]
    manifest = {'checkpoint': {'path': str(args.checkpoint.resolve()), 'sha256': sha256_file(args.checkpoint)},
                'projected_camera': {'path': str(args.trajectory_npz.resolve()), 'sha256': sha256_file(args.trajectory_npz)},
                'camera_provenance': {'path': str(args.camera_provenance.resolve()), 'sha256': sha256_file(args.camera_provenance), 'record': provenance},
                'native_config': {'path': str(cfg_path.resolve()), 'sha256': sha256_file(cfg_path)},
                'native_input_paths': {'path': str((args.native_run / 'before_opt/input_paths.json').resolve()), 'sha256': sha256_file(args.native_run / 'before_opt/input_paths.json')},
                'common_ids': {'path': str(args.common_frame_ids.resolve()), 'sha256': sha256_file(args.common_frame_ids)},
                'source_hashes': {str(p): sha256_file(p) for p in source_paths},
                'calibration': {'width': reader.W_out, 'height': reader.H_out, 'fx': reader.fx, 'fy': reader.fy,
                                'cx': reader.cx, 'cy': reader.cy, 'depth_scale': native.depth_scale,
                                'rgb_undistorted': native.disorted, 'depth_rectified': False},
                'lpips': {'network': 'alex', 'normalize': True, 'eval': True, 'no_grad': True,
                          'input_range': '[0, 1]', 'aggregation': 'per-frame, reset state before and after each frame',
                          'alexnet_weights_sha256': sha256_file(weight), 'linear_weights_sha256': sha256_file(linear_weight),
                          'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__, 'torchmetrics_version': torchmetrics.__version__},
                'training_source': backend.training_source_provenance, 'render_source_hashes': backend.source_hashes,
                'camera_note': provenance['protocol'],
                'reader_note': 'native parser and pixel operations, RGB undistorted and depth raw; no segmentation/mask writes',
                'reference_scope': 'metric semantics on retained exported frontend cameras; native backend optimized camera/exposure state not independently retained',
                'optimization_steps': 0, 'ground_truth_usage': 'native parser RGB/depth/GT timestamp association only; no camera fitting',
                'seconds': time.perf_counter() - started, 'evaluated_frames': len(report['frames'])}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps({'groups': {k: {'frames': v['frames'], 'mean': v['mean']} for k, v in report['groups'].items()}, 'manifest': manifest}, indent=2))


if __name__ == '__main__':
    main()

