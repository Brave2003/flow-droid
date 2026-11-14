"""Restore the pre-2.6 torch.load default for trusted local checkpoints.

Target runtime is torch 2.7.1 (default weights_only=True) while the sealed
source and archived results were produced with torch 2.1.0, whose default was
weights_only=False. frozen scripts call torch.load(path, map_location='cpu')
without the flag, so evaluation would otherwise refuse the sealed checkpoints.
This shim changes only the default argument; it does not alter model semantics.
"""
import torch

_original_load = torch.load


def load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_load(*args, **kwargs)


load.__doc__ = _original_load.__doc__
torch.load = load
