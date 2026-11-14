"""Load a saved Flow4D map for evaluation or fixed-map refinement, not SLAM resume."""
import copy
from types import SimpleNamespace

import torch

from .photometric import ExposureOptimizer
from .temporal import FourierTemporal, validate_fourier_profile


def _no_flow(*args, **kwargs):
    raise RuntimeError('flow inference is unavailable in an evaluation-only map')


def validate_opacity_basis(saved):
    """Reject partial or malformed independent temporal-opacity checkpoints."""
    state = saved.get('state', {})
    names = ('_gmm_opacity_means', '_gmm_opacity_scales')
    if any(k in state for k in ('_opacity_gmm_means', '_opacity_gmm_scales')):
        raise ValueError('legacy opacity basis requires explicit migration')
    present = [name in state for name in names]
    if not any(present):
        if saved.get('schema') == 'flow4d-reference.opacity.v1':
            raise ValueError('opacity schema requires independent basis')
        return
    if saved.get('schema') == 'flow4d-reference.v1':
        raise ValueError('legacy schema cannot contain independent opacity basis')
    if not all(present):
        raise ValueError('independent opacity means and scales must occur together')
    dynamic = state.get('dygs')
    for name, shared in zip(names, ('_gmm_means', '_gmm_scales')):
        value, reference = state[name], state.get(shared)
        if (not torch.is_tensor(value) or not value.is_floating_point()
                or not torch.is_tensor(reference) or value.shape != reference.shape
                or value.ndim != 2 or not bool(torch.isfinite(value).all())
                or not torch.is_tensor(dynamic) or dynamic.dtype != torch.bool
                or dynamic.ndim != 1 or value.shape[0] != int(dynamic.sum())):
            raise ValueError('invalid independent opacity basis')
    groups = saved.get('optimizer', {}).get('param_groups')
    if groups is not None and not {'gmm_opacity_means', 'gmm_opacity_scales'} <= {g.get('name') for g in groups}:
        raise ValueError('independent opacity optimizer groups missing')


def _validate_fourier_checkpoint(saved, options):
    """Reject incomplete temporal topology/configuration before CUDA allocation."""
    profile = validate_fourier_profile(options)
    if options.get('temporal_model', 'gmm') != 'fourier':
        return
    if profile == 'faithful':
        model = saved.get('config', {}).get('model_params', {})
        train = saved.get('config', {}).get('Training', {})
        expected_model = dict(temporal_model='fourier', fourier_profile='faithful',
                              fourier_order=4, fourier_opacity_bias=2.,
                              fourier_opacity_bias_lr=.01, fourier_coefficient_lr=.001, fourier_birth_lr=.04)
        expected_train = dict(fourier_highfreq_loss=.001, temporal_opacity_loss=.001)
        groups = saved.get('optimizer', {}).get('param_groups', [])
        rates = {g['name']: g['lr'] for g in groups if 'name' in g and 'lr' in g}
        expected_rates = {'fourier_opacity_bias': .01, 'fourier_birth': .04, **{f'fourier_{key}': .001 for key in
                          ('opacity_cos', 'opacity_sin', 'rotation_cos', 'rotation_sin', 'rotation_bias')}}
        if (any(model.get(k) != v for k, v in expected_model.items())
                or any(train.get(k) != v for k, v in expected_train.items())
                or any(rates.get(k) != v for k, v in expected_rates.items())):
            raise ValueError('faithful Fourier checkpoint configuration or Adam rates do not match the profile')
    temporal = saved.get('temporal_state')
    state = saved.get('state', {})
    dynamic = state.get('dygs')
    if not isinstance(temporal, dict) or not torch.is_tensor(dynamic) or dynamic.dtype != torch.bool or dynamic.ndim != 1:
        raise ValueError('Fourier checkpoint lacks temporal state or dynamic mask')
    count = int(dynamic.sum())
    module = FourierTemporal(options.get('fourier_order', 2), saved['nframes'], 'cpu',
                             opacity_bias=options.get('fourier_opacity_bias', 8.), profile=profile)
    expected = {f'fourier_{key}': (count, *shape) for key, shape in module.shapes.items()}
    if set(temporal) != set(expected):
        raise ValueError('Fourier checkpoint temporal fields differ from the model')
    for name, shape in expected.items():
        value = temporal[name]
        if (not torch.is_tensor(value) or not value.is_floating_point()
                or tuple(value.shape) != shape or not bool(torch.isfinite(value).all())):
            raise ValueError(f'Fourier checkpoint invalid temporal shape or values: {name}')
    birth = temporal['fourier_birth']
    if bool(((birth < 0) | (birth > 1)).any()):
        raise ValueError('Fourier checkpoint birth must be normalized frame/nframes')
    if any(name.startswith(('_gmm_', '_rot_')) for name in state):
        raise ValueError('Fourier checkpoint cannot contain GMM temporal state')


def load_map(checkpoint, output, device, *, trainable=False, overrides=None, flow_estimator=None):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('schema') not in ('flow4d-reference.v1', 'flow4d-reference.opacity.v1'):
        raise ValueError('unsupported saved-map schema')
    if saved.get('schema') == 'flow4d-reference.opacity.v1' and trainable:
        raise ValueError('opacity checkpoint is evaluation-only; fresh optimizer resume is not implemented')
    if 'refinement_completed' not in saved:
        raise ValueError('checkpoint lacks explicit photometric stage; use a stage-tagged archive')
    options = {**saved['options'],**(overrides or {})}
    if options.get('nonrigid_evidence', False) != saved['options'].get('nonrigid_evidence', False):
        raise ValueError('evidence mask changes require a fresh map, not checkpoint relabelling')
    if options.get('bidirectional_score', False) != saved['options'].get('bidirectional_score', False):
        raise ValueError('evidence score changes require a fresh map, not checkpoint relabelling')
    if options.get('temporal_motion_support', False) != saved['options'].get('temporal_motion_support', False):
        raise ValueError('evidence support changes require a fresh map, not checkpoint relabelling')
    for name in ('mask_source', 'mask_cache', 'flow_validity_masking'):
        if options.get(name) != saved['options'].get(name):
            raise ValueError('mask-source changes require a fresh map, not checkpoint relabelling')
    for name,default in (('surface_birth',False),('surface_thickness_ratio',.25)):
        if options.get(name,default) != saved['options'].get(name,default):
            raise ValueError('birth geometry changes require a fresh map, not checkpoint relabelling')
    if options.get('temporal_model','gmm')!=saved['options'].get('temporal_model','gmm'):
        raise ValueError('temporal model changes require a fresh map, not checkpoint relabelling')
    if options.get('fourier_profile','legacy')!=saved['options'].get('fourier_profile','legacy'):
        raise ValueError('Fourier profile changes require a fresh map, not checkpoint relabelling')
    if options.get('temporal_model')=='fourier' and int(options.get('fourier_order',2))!=int(saved['options'].get('fourier_order',2)):
        raise ValueError('Fourier capacity changes require a fresh map')
    if options.get('temporal_model')=='fourier' and options.get('fourier_opacity_bias',8.)!=saved['options'].get('fourier_opacity_bias',8.):
        raise ValueError('Fourier birth bias changes require a fresh map')
    validate_opacity_basis(saved)
    _validate_fourier_checkpoint(saved, options)
    if saved['refinement_completed'] and bool(options.get('refine_exposure',False)) != bool(saved['options'].get('refine_exposure',False)):
        raise ValueError('cannot change the image model of an already-refined checkpoint')
    from .flow4d_backend import Flow4DBackend, FlowCamera
    from ..evaluation.run_report import source_record
    backend = Flow4DBackend(options,device,output,nframes=saved['nframes'],
                           flow_estimator=flow_estimator if trainable else _no_flow)
    if 'background' in saved:
        backend.background=saved['background'].to(backend.device)
    backend.config = copy.deepcopy(saved['config'])
    backend.config['Results']['save_dir'] = str(backend.output)
    if 'geometry_depth' in options:
        backend.config['Training']['geometry_depth'] = options['geometry_depth']
    backend.pipeline_params = SimpleNamespace(**backend.config['pipeline_params'])
    backend.opt_params = SimpleNamespace(**backend.config['opt_params'])
    gs = backend.gaussians
    gs.config = backend.config
    with torch.cuda.device(backend.device):
        for name,value in saved['state'].items():
            value = value.to(backend.device)
            setattr(gs,name,torch.nn.Parameter(value,requires_grad=trainable and name!='_tstart')
                    if value.is_floating_point() else value)
        gs._delta_xyz = torch.nn.ParameterList([
            torch.nn.Parameter(value.to(backend.device),requires_grad=trainable) for value in saved['offsets']])
        gs.kf_list = list(saved['kf_list'])
        if gs.fourier is not None:
            if saved.get('temporal_state') is None:
                raise ValueError('Fourier checkpoint lacks temporal state')
            gs.fourier.bind({k:torch.nn.Parameter(v.to(backend.device),requires_grad=trainable and k!='fourier_birth')
                             for k,v in saved['temporal_state'].items()})
        gs.max_radii2D = torch.zeros(len(gs.get_xyz),device=backend.device)
        if saved.get('sampling_rng_state') is not None:
            gs.sampling_rng.bit_generator.state = saved['sampling_rng_state']
        for frame,fields in saved['cameras'].items():
            values = {name:(value.to(backend.device) if torch.is_tensor(value) and name!='original_image' else value)
                      for name,value in fields.items()}
            if 'source_w2c' not in values:
                values['source_w2c'] = values['w2c'].clone()
            for name in ('cam_rot_delta','cam_trans_delta'):
                if name in values:
                    values[name] = values[name].detach().clone().zero_()
            for name in ('exposure_a','exposure_b'):
                values[name] = torch.nn.Parameter(values[name],requires_grad=trainable)
            backend.viewpoints[int(frame)] = FlowCamera(**values,backend=backend)
        if trainable:
            gs.training_setup(backend.opt_params)
            groups = {group['name']:group for group in gs.optimizer.param_groups}
            gs.optimizer.param_groups = [groups[group['name']] for group in saved['optimizer']['param_groups']]
            gs.optimizer.load_state_dict(saved['optimizer'])
            if backend.persistent_exposure:
                if saved.get('exposure_frames') is None:
                    raise ValueError('persistent refinement needs a checkpoint with complete exposure state')
                backend.exposure_state = ExposureOptimizer()
                for frame in saved['exposure_frames']:
                    backend.exposure_state.add(frame,backend.viewpoints[frame])
                backend.keyframe_optimizers = backend.exposure_state.optimizer
                backend.keyframe_optimizers.load_state_dict(saved['exposure_optimizer'])
    backend.iteration_count = saved['global_iteration']
    backend.refinement_completed = saved.get('refinement_completed',False)
    backend._checkpoint_loaded,backend._checkpoint_trainable = True,trainable
    backend.parent_checkpoint = source_record(checkpoint)
    backend.training_source_provenance = {'source_commit':saved.get('source_commit'),
                                          'source_hashes':saved.get('source_hashes')}
    return backend
