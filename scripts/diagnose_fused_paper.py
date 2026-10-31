"""Render three fixed frames from existing maps for spatial diagnosis."""
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.flow_droid.mapping.checkpoint import load_map
from src.flow_droid.mapping.flow4d_mapper import projection_for_dataset
from src.flow_droid.mapping.reference.renderer import render
from src.flow_droid.evaluation.reconstruction import temporal_weights
from src.utils.camera_utils import Camera


def main():
    root = Path('Outputs/fused_reliability_20261029').resolve()
    output = root / 'paper_protocol/diagnostic'
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    native_root = Path('/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM')
    sys.path.insert(0, str(native_root))
    spec = importlib.util.spec_from_file_location('native_reader_diagnostic', native_root / 'utils/dataset.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = yaml.safe_load(Path('Outputs/metric3d_full439_20261028/native/effective_config.yaml').read_text())
    native = module.TUMDataset(None, None, cfg)
    paper_path = Path('/tmp/flow-droid-fourier-paper439-20261028/src/flow_droid/evaluation/paper.py')
    spec = importlib.util.spec_from_file_location('src.flow_droid.evaluation.paper', paper_path)
    paper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = paper
    spec.loader.exec_module(paper)
    reader = paper.NativeReaderAdapter(native)
    frames = (96, 220, 350)
    views = {}
    for frame in frames:
        _, rgb, depth, _ = reader[frame]
        views[frame] = (rgb.squeeze(0).cuda(), depth.cuda())
    renders = {}
    for arm in ('base', 'u'):
        backend = load_map(root / arm / 'bonn_balloon/flow4d/flow4d_map.pt', output / (arm + '_state'), 'cuda:0')
        with np.load(root / 'paper_protocol' / (arm + '-cameras.npz')) as data:
            poses = data['c2w']
        projection = projection_for_dataset(reader).cuda()
        nodes = backend.gaussians.kf_list
        renders[arm] = {}
        with torch.no_grad():
            for frame in frames:
                rgb, depth = views[frame]
                w2c = torch.as_tensor(np.linalg.inv(poses[frame]), device='cuda', dtype=torch.float32)
                view = Camera(frame, rgb, depth.cpu().numpy(), w2c, projection,
                              reader.fx, reader.fy, reader.cx, reader.cy, reader.fovx, reader.fovy,
                              reader.H_out, reader.W_out, device='cuda:0')
                view.update_RT(w2c[:3, :3], w2c[:3, 3])
                camera = backend._camera(frame, view, rgb, depth, torch.zeros_like(depth))
                left, right, weight = temporal_weights(frame, nodes)
                offset = (1-weight)*backend.gaussians._delta_xyz[left] + weight*backend.gaussians._delta_xyz[right]
                image = render(camera, backend.gaussians, backend.pipeline_params, backend.background,
                               dx=offset, ds=0, dr=0)['render'].clamp(0, 1)
                renders[arm][frame] = image.permute(1, 2, 0).cpu().numpy()
        del backend
        torch.cuda.empty_cache()
    stats = []
    for frame in frames:
        rgb, depth = views[frame]
        gt = rgb.permute(1, 2, 0).cpu().numpy()
        native_image = np.asarray(Image.open(Path('Outputs/paper_metric_validation_20261028/native_post') /
                                             f'{frame:06d}_raw.png')).astype(np.float32) / 255
        fig, axes = plt.subplots(2, 4, figsize=(17, 7), constrained_layout=True)
        axes[0, 0].imshow(gt); axes[0, 0].set_title('RGB target, 640×480')
        axes[1, 0].imshow((depth.cpu().numpy() > 0), cmap='gray'); axes[1, 0].set_title('Raw depth valid')
        row = {'frame_id': frame}
        for col, (label, image) in enumerate((('Native export', native_image),
                                               ('Base own pose', renders['base'][frame]),
                                               ('U own pose', renders['u'][frame])), 1):
            error = np.abs(image - gt)
            axes[0, col].imshow(image); axes[0, col].set_title(label)
            axes[1, col].imshow(np.clip(error * 3, 0, 1)); axes[1, col].set_title('Absolute RGB error ×3')
            border = np.zeros(gt.shape[:2], bool); border[:10] = True; border[-10:] = True
            border[:, :10] = True; border[:, -10:] = True
            row[label] = {'full_mse': float(np.mean((image-gt)**2)),
                          'border10_mse': float(np.mean((image-gt)[border]**2)),
                          'interior_mse': float(np.mean((image-gt)[~border]**2))}
        for axis in axes.flat: axis.axis('off')
        fig.suptitle(f'Frame {frame}: fixed probes, distinct own estimated cameras')
        fig.savefig(output / f'frame-{frame:03d}.png', dpi=130)
        plt.close(fig)
        stats.append(row)
    (output / 'diagnostics.json').write_text(json.dumps({'frames': stats,
        'note': 'native saved PNG is 8-bit quantized; own cameras differ; border is 10 pixels'}, indent=2))


if __name__ == '__main__':
    main()
