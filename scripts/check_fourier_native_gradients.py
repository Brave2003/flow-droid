"""Check RGB-D rasterization gradients on a saved Fourier map without training."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from src.flow_droid.mapping.checkpoint import load_map, _no_flow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be fresh')
    backend = load_map(args.checkpoint, args.output / 'render_state', 'cuda:0',
                       trainable=True, flow_estimator=_no_flow)
    temporal = backend.gaussians.fourier
    if temporal is None or temporal.profile != 'faithful' or temporal.order != 4:
        raise RuntimeError('native gate requires faithful Fourier K=4')
    if not bool(backend.gaussians.dygs.any()):
        raise RuntimeError('native gate requires observed dynamic Gaussians')
    names = [key for key in temporal.fields if key != 'birth']
    records = []
    maxima = {key: 0. for key in names}
    with torch.cuda.device(backend.device):
        for frame in sorted(backend.viewpoints, reverse=True)[:8]:
            camera = backend.viewpoints[frame]
            package = backend.render(frame)
            target = camera.original_image.to(backend.device)
            depth = torch.as_tensor(camera.depth, device=backend.device)
            valid = torch.isfinite(depth) & (depth > 0)
            loss = (package['render'] - target).square().mean()
            loss = loss + .05 * (package['depth'][0][valid] - depth[valid]).abs().mean()
            gradients = torch.autograd.grad(loss, [temporal.fields[key] for key in names],
                                            allow_unused=True)
            norms = {}
            for key, gradient in zip(names, gradients):
                if gradient is None or not bool(torch.isfinite(gradient).all()):
                    raise RuntimeError(f'native RGB-D gradient missing or nonfinite: {key}')
                norms[key] = float(gradient.double().norm())
                maxima[key] = max(maxima[key], norms[key])
            records.append(dict(frame_id=frame, rgbd_loss=float(loss.detach()), gradient_norms=norms))
    if maxima['opacity_bias'] <= 0 or max(value for key, value in maxima.items() if key.startswith('rotation')) <= 0:
        raise RuntimeError('native RGB-D renderer did not produce both opacity and rotation gradients')
    report = dict(status='passed', protocol='RGB-D render loss only; no temporal regularizer or optimizer step',
                  source_commit=backend.source_commit, checkpoint=str(args.checkpoint.resolve()),
                  order=temporal.order, dynamic_gaussians=int(backend.gaussians.dygs.sum()),
                  maximum_gradient_norms=maxima, frames=records)
    (args.output / 'gradients.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
