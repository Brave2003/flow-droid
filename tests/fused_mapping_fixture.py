"""CPU regressions for the optional source-style Fourier profile."""
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch



class _TraceFourier:
    def __init__(self, value):
        self.value, self.calls = value, []

    def regularization(self, base, dynamic, node_ids, known_ids):
        self.calls.append((list(node_ids), list(known_ids)))
        return self.value * .1


class _CpuGaussians:
    def __init__(self, with_fourier=True):
        self.value = torch.nn.Parameter(torch.tensor(1.))
        self.fourier = _TraceFourier(self.value) if with_fourier else None
        self.dygs = torch.tensor([True])
        self.kf_list = [0, 2, 5, 7]
        self.max_radii2D = torch.zeros(1)
        self.optimizer = torch.optim.SGD([self.value], lr=0.)
        self.deform_init = False

    @property
    def get_opacity(self):
        return self.value.reshape(1, 1) * 0 + .5

    @property
    def get_scaling(self):
        return self.value.expand(1, 3) * 0 + 1

    def get_delta_xyz(self, index):
        return torch.zeros(1, 3)

    def add_densification_stats(self, *args, **kwargs):
        pass

    def densify_and_prune(self, *args, **kwargs):
        pass

    def update_learning_rate(self, *args):
        pass


def _fake_render(camera, gaussians, *args, **kwargs):
    zero = gaussians.value * 0
    return dict(render=zero.expand(3, 2, 2), depth=zero.expand(1, 2, 2),
                opacity=zero.expand(1, 2, 2), viewspace_points=zero.expand(1, 3),
                visibility_filter=torch.ones(1, dtype=torch.bool), radii=torch.ones(1),
                n_touched=torch.ones(1))


def _mapping_fixture(with_fourier=True):
    from src.flow_droid.mapping.reference.mapping import ReferenceMapping
    mapper = ReferenceMapping()
    mapper.gaussians = _CpuGaussians(with_fourier)
    mapper.viewpoints = {i: SimpleNamespace(uid=i, original_image=torch.zeros(3, 2, 2),
                                            depth=torch.zeros(2, 2).numpy(),
                                            motion_mask=torch.ones(2, 2, dtype=torch.bool))
                         for i in mapper.gaussians.kf_list}
    mapper.config = {'Training': {'pose_window': 0, 'flow_loss': 0., 'window_size': 3,
                                  'mask_loss': 0.}, 'Results': {'save_dir': '/tmp'}}
    mapper.options = {'view_limit': 1, 'history_views': 0, 'refine_view_limit': 2,
                      'memory_efficient': True}
    mapper.opt_params = SimpleNamespace(lambda_dssim=0.)
    mapper.pipeline_params = None
    mapper.background = torch.zeros(3)
    mapper.save_results = False
    mapper.dynamic_model = 'offset'
    mapper.sd = True
    mapper.iteration_count = 0
    mapper.last_sent = 0
    mapper.gaussian_update_every = 10000
    mapper.gaussian_update_offset = -1
    mapper.gaussian_reset = 10000
    mapper.keyframe_optimizers = torch.optim.SGD([torch.nn.Parameter(torch.tensor(0.))], lr=0.)
    mapper.keyframe_scheduler = torch.optim.lr_scheduler.LambdaLR(mapper.keyframe_optimizers, lambda _: 1.)
    mapper.refine_iterations = 2
    mapper.loss_history, mapper.refine_history = [], []
    mapper.record_optimization = lambda *args: mapper.loss_history.append(mapper.last_loss)
    mapper.record_refinement = lambda iteration, loss, views: mapper.refine_history.append((float(loss.detach()), list(views)))
    return mapper



