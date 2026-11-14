#!/usr/bin/env python3
"""Identify currently installed LPIPS implementation and its weight files."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import lpips
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

package = Path(lpips.__file__).resolve().parent
paths = {'lpips_module': package / 'lpips.py', 'calibration': package / 'weights' / 'v0.1' / 'alex.pth',
         'alexnet_backbone': Path(torch.hub.get_dir()) / 'checkpoints' / 'alexnet-owt-7be5be79.pth'}
result = {'python': sys.executable, 'lpips_version': importlib.metadata.version('lpips'),
          'files': {k: {'path': str(v), 'sha256': sha(v)} for k, v in paths.items()},
          'scope': 'current environment only; does not prove historical environment was unchanged'}
print(json.dumps(result, indent=2), flush=True)
