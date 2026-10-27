"""Single-instance Flow4D RAFT inference, without YOLO or frontend changes."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import torch
import torch.nn.functional as F


class FlowEstimator:
    def __init__(self, weights, device='cuda', scale=.5, iterations=12):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f'RAFT weights not found: {path}; provide mapping.u2d.raft_weights')
        if not 0 < scale <= 1 or iterations < 1:
            raise ValueError('invalid RAFT scale/iteration budget')
        from thirdparty.flow4d_raft.raft import RAFT
        self.device, self.scale, self.iterations = torch.device(device), scale, iterations
        # Loading an extra network must not advance native static densification RNG.
        with torch.random.fork_rng(devices=[]):
            self.model = RAFT(SimpleNamespace(small=False, mixed_precision=False))
        state = torch.load(path, map_location='cpu', weights_only=True)
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        with path.open('rb') as handle:
            self.weight_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(handle.read()).hexdigest()

    @torch.no_grad()
    def __call__(self, first, second):
        from thirdparty.flow4d_raft.utils.utils import InputPadder
        if first.shape != second.shape or first.shape[0] != 3:
            raise ValueError('RAFT expects matching RGB CHW images')
        h, w = first.shape[-2:]
        shape = (max(128, round(h*self.scale)), max(128, round(w*self.scale)))
        a, b = [F.interpolate(image[None].to(self.device).float(), shape,
                             mode='bilinear', align_corners=False)*255.
                for image in (first, second)]
        padder = InputPadder(a.shape)
        a, b = padder.pad(a, b)
        _, flow = self.model(a, b, iters=self.iterations, test_mode=True)
        flow = F.interpolate(padder.unpad(flow), (h, w), mode='bilinear', align_corners=False)[0]
        flow[0] *= w/shape[1]
        flow[1] *= h/shape[0]
        return flow
