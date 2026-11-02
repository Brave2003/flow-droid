"""Preflight and child-failure handling for the opt-in fused backend."""
from pathlib import Path
import math


def validate_opacity_ray_options(options):
    enabled = options.get('refine_opacity_only', False)
    if not isinstance(enabled, bool):
        raise ValueError('refine_opacity_only must be boolean')
    try:
        weight = float(options.get('refine_opacity_ray_weight', 0.))
        threshold = float(options.get('refine_opacity_ray_min_weight', .01))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('invalid opacity ray options') from error
    if not math.isfinite(weight) or weight < 0 or not math.isfinite(threshold) or threshold < .01:
        raise ValueError('invalid opacity ray weight or threshold')
    samples = options.get('refine_opacity_ray_samples', 1)
    if type(samples) is not int or samples < 1:
        raise ValueError('refine_opacity_ray_samples must be a positive integer')
    if weight and not enabled:
        raise ValueError('ray loss requires opacity-only refinement')
    if enabled and options.get('refine_exposure', False):
        raise ValueError('opacity-only refinement freezes exposure')


def validate_flow4d_refinement(options):
    validate_opacity_ray_options(options)
    """Reject invalid final-stage settings before creating CUDA workers."""
    if type(options.get('screen_radius_pruning', True)) is not bool:
        raise ValueError('screen_radius_pruning must be a boolean')
    from .prebirth_pose import validate_relative_prior_weight
    validate_relative_prior_weight(options.get('prebirth_pose_relative_prior_weight', 0.))
    causal = options.get('causal_pose_iterations', 0)
    if type(causal) is not int or causal < 0:
        raise ValueError('causal_pose_iterations must be a nonnegative integer')
    if causal and any(options.get(name, 0) for name in
                      ('prebirth_pose_iterations', 'geometric_pose_window', 'pose_window',
                       'pose_feedback', 'prebirth_pose_relative_prior_weight')):
        raise ValueError('causal_pose_iterations requires legacy camera fitters and pose_feedback disabled')
    for name, default in (('refine_iterations', 0), ('refine_view_limit', 0),
                          ('refine_seed', 43), ('prebirth_pose_iterations', 0)):
        raw = options.get(name, default)
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f'{name} must be a nonnegative integer') from error
        if (isinstance(raw, bool) or not math.isfinite(value)
                or value < 0 or value != int(value)):
            raise ValueError(f'{name} must be a nonnegative integer')
        if name == 'refine_seed' and value >= 2 ** 32:
            raise ValueError('refine_seed must be below 2**32')
    try:
        weight = float(options.get('refine_isotropic_weight',
                                   options.get('isotropic_weight', 10.)))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('refine_isotropic_weight must be finite and nonnegative') from error
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('refine_isotropic_weight must be finite and nonnegative')


def validate_config(config):
    mapping = config.get('mapping', {})
    tracking = config.get('tracking', {})
    causal_iterations = mapping.get('flow4d', {}).get('causal_pose_iterations', 0)
    if type(causal_iterations) is not int or causal_iterations < 0:
        raise ValueError('causal_pose_iterations must be a nonnegative integer')
    if causal_iterations and (not tracking.get('causal_tracking', False)
            or not mapping.get('enable') or mapping.get('backend') != 'flow4d'):
        raise ValueError('causal_pose_iterations requires causal tracking and enabled Flow4D mapping')
    depth_prior = tracking.get('depth_prior', 'learned')
    depth_filter = tracking.get('sensor_depth_filter','none')
    if depth_filter not in ('none','edges') or (depth_filter != 'none' and depth_prior not in ('sensor','hybrid')):
        raise ValueError('sensor_depth_filter must be none, or edges with sensor/hybrid input')
    if tracking.get('causal_tracking',False):
        if mapping.get('enable') and mapping.get('backend') != 'flow4d':
            raise ValueError('causal tracking supports tracker-only or shared Flow4D mapping')
        if tracking.get('uncertainty_params',{}).get('enable_bidirectional_uncer',False):
            raise ValueError('causal tracking currently uses source-view uncertainty only')
        flow4d_options = mapping.get('flow4d', {})
        if ((tracking.get('frontend',{}).get('enable_loop') or tracking.get('frontend',{}).get('enable_online_ba')
                or tracking.get('backend',{}).get('final_ba'))
                and not flow4d_options.get('allow_ba', False)):
            raise ValueError('causal comparisons require loop/global BA disabled')
    if depth_prior not in ('learned','sensor','hybrid'):
        raise ValueError('tracking.depth_prior must be learned, sensor, or hybrid')
    if depth_prior in ('sensor','hybrid'):
        if not tracking.get('backend', {}).get('metric_depth_reg', False):
            raise ValueError('sensor prior requires metric_depth_reg in existing BA')
        if mapping.get('enable') and mapping.get('backend') != 'flow4d':
            raise ValueError('sensor prior supports tracker-only or shared Flow4D mapping')
    if mapping.get('backend') == 'flow4d':
        tracking = config.get('tracking', {})
        u = tracking.get('uncertainty_params', {})
        if not mapping.get('enable') or mapping.get('u2d', {}).get('enable', False):
            raise ValueError('Flow4D shared backend cannot run the mixed u2d mapper')
        if not u.get('activate') or not u.get('enable_affine_transform'):
            raise ValueError('Flow4D requires original DROID-W uncertainty/affine')
        if u.get('source', 'original') != 'original':
            raise ValueError('frontend uncertainty must remain original')
        options = mapping.get('flow4d', {})
        if ((tracking.get('frontend', {}).get('enable_loop') or tracking.get('frontend', {}).get('enable_online_ba')
                or tracking.get('backend', {}).get('final_ba'))
                and not options.get('allow_ba', False)):
            raise ValueError('reference comparisons require loop/global BA disabled')
        if (config.get('gui') or config.get('visualization', {}).get('enable')
                or config.get('visualization', {}).get('final_refine')):
            raise ValueError('use mapping.flow4d.refine_iterations and saved reconstruction artifacts')
        options = mapping.get('flow4d', {})
        validate_flow4d_refinement(options)
        from .temporal import validate_fourier_profile
        validate_fourier_profile(options)
        stride=options.get('observation_stride',0)
        if int(stride)!=stride or int(stride)<0:
            raise ValueError('observation_stride must be a nonnegative integer')
        pose_window=options.get('pose_window',0)
        if int(pose_window)!=pose_window or int(pose_window)<0:
            raise ValueError('pose_window must be a nonnegative integer')
        if min(int(options.get('init_iterations',1050)),int(options.get('iterations',50))) < 1:
            raise ValueError('positive Flow4D budgets required')
        if not Path(options.get('raft_weights','pretrained/raft-things.pth')).is_file():
            raise FileNotFoundError('provide Flow4D RAFT weights before starting processes')
        return
    dynamic = mapping.get('u2d', {})
    if not dynamic.get('enable', False):
        return
    tracking = config.get('tracking', {})
    uncertainty = tracking.get('uncertainty_params', {})
    if not mapping.get('enable') or mapping.get('dynamic', {}).get('enable', False):
        raise ValueError('u2d requires only the original mapper, not the old core mapper')
    if uncertainty.get('source', 'original') != 'original' or uncertainty.get('ba_prior', {}).get('mode', 'shadow') != 'shadow':
        raise ValueError('u2d cannot replace or feed back into original DROID uncertainty')
    if not uncertainty.get('activate') or not uncertainty.get('enable_affine_transform'):
        raise ValueError('original uncertainty and affine must remain enabled')
    frontend = tracking.get('frontend', {})
    if frontend.get('enable_loop') or frontend.get('enable_online_ba') or tracking.get('backend', {}).get('final_ba'):
        raise ValueError('u2d comparisons require loop/global BA disabled')
    if mapping.get('full_resolution') or mapping.get('Training', {}).get('spherical_harmonics'):
        raise ValueError('u2d first version requires native resolution and SH degree zero')
    if float(dynamic.get('u_threshold', .7)) != .7:
        raise ValueError('u2d candidate threshold must match native static birth threshold 0.7')
    if int(dynamic.get('iterations', 20)) <= 0 or float(dynamic.get('fallback_fps', 30)) <= 0:
        raise ValueError('positive iteration/fallback fps budget required')
    if not Path(dynamic.get('raft_weights', 'pretrained/raft-things.pth')).is_file():
        raise FileNotFoundError('provide mapping.u2d.raft_weights before starting SLAM processes')


def wait_for_children(children):
    """An exited mapper must not leave a sibling blocked on pipe.recv/barrier."""
    try:
        while True:
            failures = [(child.pid, child.exitcode) for child in children
                        if child.exitcode is not None and child.exitcode != 0]
            if failures:
                raise RuntimeError(f'SLAM child failure: {failures}')
            alive = [child for child in children if child.is_alive()]
            if not alive:
                return
            alive[0].join(timeout=.1)
    except BaseException:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            child.join(timeout=5)
        raise


def validate_output(config, output):
    if (config.get('mapping', {}).get('u2d', {}).get('enable', False)
            or config.get('mapping', {}).get('backend') == 'flow4d'
            or config.get('tracking', {}).get('depth_prior') in ('sensor', 'hybrid')
            or config.get('tracking', {}).get('causal_tracking',False)):
        path = Path(output)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f'refusing to overwrite previous mapping run: {path}; choose a new --output')
