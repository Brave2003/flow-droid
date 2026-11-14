#!/usr/bin/env python3
"""Independent TUM no-mask/YOLO runs, restricted to physical GPUs 0 and 2."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import yaml

HOME = Path('/home/brave')
LIVE = HOME / 'code/Flow-Droid-live-runs/brave'
ROOT = LIVE / 'online-mask-independent-20261111'
SOURCE = ROOT / 'source'
RUNNER = LIVE / 'motion-20261103/runner.py'
CONTROL_PLAN = LIVE / 'online-uonly-tum-20261111/plan.json'
SEAL = HOME / 'code/Flow-Droid-live-runs/lishui/motion-source-b5bc2b0/seal.json'
METRICS = HOME / 'code/baselines-reval/evaluator/metrics.py'
PY = str(HOME / '.local/share/flow-droid/env/bin/python')
WEIGHTS = HOME / 'code/flow-droid-tools/mask-source-study-assets/yolov9e-seg.pt'
ASSIGNMENT = {0: ['sitting_static', 'walking_static', 'sitting_xyz'],
              2: ['sitting_rpy', 'walking_xyz', 'walking_rpy']}
CHANGED = {'src/flow_droid/mapping/flow4d_mapper.py', 'src/flow_droid/mapping/flow4d_backend.py',
           'src/flow_droid/mapping/reference/mapping.py'}
EXTRAS = {'src/flow_droid/mapping/mask_source.py', 'scripts/prepare_online_yolo_masks.py',
          'scripts/prepare_mask_source_inputs.py', 'tests/test_online_mask_revision.py',
          'tests/test_mask_source.py'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def source_manifest():
    seal = json.loads(SEAL.read_text())
    actual = {name: digest(SOURCE / name) for name in seal['files']}
    mismatch = [name for name, sha in seal['files'].items()
                if name not in CHANGED and actual[name] != sha]
    unchanged_overlays = [name for name in CHANGED if actual[name] == seal['files'][name]]
    if mismatch or unchanged_overlays:
        raise RuntimeError(f'unexpected snapshot changes: mismatches={mismatch}, overlays_not_changed={unchanged_overlays}')
    actual.update({name: digest(SOURCE / name) for name in EXTRAS})
    return {'base_seal_sha256': digest(SEAL), 'base_revision': seal['head'],
            'files': actual, 'changed_from_base': sorted(CHANGED), 'additional_files': sorted(EXTRAS)}


def verify_source():
    saved = json.loads((ROOT / 'source_manifest.json').read_text())
    for name, expected in saved['files'].items():
        if digest(SOURCE / name) != expected:
            raise RuntimeError(f'experiment snapshot changed: {name}')
    if digest(SEAL) != saved['base_seal_sha256']:
        raise RuntimeError('baseline source seal changed')
    return {'base_revision': saved['base_revision'], 'checked_files': len(saved['files']),
            'snapshot_manifest_sha256': digest(ROOT / 'source_manifest.json')}


def old_cache(scene):
    group = ('mask-source-20261105-rpy-recovery' if scene.endswith('_rpy')
             else 'mask-source-20261105-tum/scientific')
    return LIVE / group / scene / 'prepare/shared/yolo_masks'


def prepare():
    if (ROOT / 'plan.json').exists():
        raise FileExistsError('campaign already prepared; never overwrite')
    manifest = source_manifest()
    for folder in ('configs', 'jobs', 'workers', 'cache'):
        (ROOT / folder).mkdir(exist_ok=False)
    (ROOT / 'compat').symlink_to(LIVE / 'motion-20261103/compat', target_is_directory=True)
    atomic_json(ROOT / 'source_manifest.json', manifest)
    control = json.loads(CONTROL_PLAN.read_text())['scenes']
    scenes = {}
    for seq in [s for group in ASSIGNMENT.values() for s in group]:
        prior = control[seq]
        scene = prior['scene']
        cfg_path = Path(prior['control_run']) / 'cfg.yaml'
        if digest(cfg_path) != prior['control_cfg_sha256']:
            raise RuntimeError(f'control config changed: {scene}')
        base = yaml.safe_load(cfg_path.read_text())
        if (base['scene'] != scene or base['setup_seed'] != 43 or
                base['stride'] != 1 or base['max_frames'] != -1):
            raise RuntimeError(f'unexpected control settings: {scene}')
        cache = ROOT / 'cache' / scene
        jobs = {}
        for arm in ('none', 'yolo'):
            cfg = copy.deepcopy(base)
            cfg.pop('inherit_from', None)
            cfg['data']['output'] = str(ROOT / 'jobs' / scene / arm / 'train/attempt-001/run')
            options = cfg['mapping']['flow4d']
            options.update(mask_source=arm, nonrigid_evidence=False, temporal_motion_support=False,
                           bidirectional_score=False, flow_validity_masking=True)
            if arm == 'yolo':
                options['mask_cache'] = str(cache)
            else:
                options.pop('mask_cache', None)
            path = ROOT / 'configs' / f'{scene}-{arm}.yaml'
            with path.open('x') as f:
                yaml.safe_dump(cfg, f, sort_keys=True)
            jobs[arm] = {'config': str(path), 'config_sha256': digest(path)}
        scenes[seq] = {'scene': scene, 'frames': prior['frames'], 'control_run': prior['control_run'],
                       'control_reference_sha256': prior['control_reference_sha256'],
                       'control_cfg_sha256': prior['control_cfg_sha256'],
                       'required_free_gpu_mib': prior['required_free_gpu_mib'],
                       'old_yolo_cache': str(old_cache(scene)), 'yolo_cache': str(cache), 'arms': jobs}
    payload = {'status': 'prepared', 'created_unix': time.time(), 'assignment': ASSIGNMENT,
               'source_manifest_sha256': digest(ROOT / 'source_manifest.json'),
               'driver_sha256': digest(Path(__file__)), 'metrics_sha256': digest(METRICS),
               'yolo_weights_sha256': digest(WEIGHTS), 'scenes': scenes,
               'protocol': 'fresh online tracking and mapping; mapping mask only; common SE3 GT; full-frame evaluation',
               'flow_validity_masking': True, 'motion_support': False,
               'warnings': ['historical U-only uses an earlier source and evaluation setting',
                            'mapper mask does not replace tracker uncertainty',
                            'flow validity masking differs from the earlier current-code U-only run',
                            'per-frame metrics include mapping views']}
    atomic_json(ROOT / 'plan.json', payload)
    print(json.dumps({'status': 'prepared', 'assignment': ASSIGNMENT, 'jobs': 12}), flush=True)


def verify_cache(cache, count):
    import numpy as np
    manifest = json.loads((cache / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['frame_ids'] != list(range(count))
            or [row['frame'] for row in manifest['masks']] != list(range(count))):
        raise ValueError('YOLO cache does not cover every input frame')
    for row in manifest['masks']:
        path = cache / f"{row['frame']}.npz"
        if digest(path) != row['mask_sha256']:
            raise ValueError(f'YOLO cache changed: {path}')
        with np.load(path, allow_pickle=False) as f:
            mask = f['dynamic']
            if mask.dtype != np.bool_ or list(mask.shape) != manifest['shape']:
                raise ValueError(f'invalid cached mask: {path}')
    return {'sha256': digest(cache / 'manifest.json'), 'frames': count,
            'reused': manifest['reused'], 'inferred': manifest['inferred'],
            'preparation_seconds': manifest['preparation_wall_seconds'],
            'inference_seconds': manifest['inference_wall_seconds']}


def verify_map_masks(run, arm, cache):
    import numpy as np
    import torch
    payload = torch.load(run / 'flow4d/flow4d_map.pt', map_location='cpu', weights_only=False)
    cameras = payload['cameras']
    if not cameras:
        raise ValueError('map contains no cameras')
    if payload['options'].get('mask_source') != arm or payload['options'].get('nonrigid_evidence'):
        raise ValueError('saved map configuration is not the requested external mask arm')
    for frame, data in cameras.items():
        actual = data['motion_mask'].cpu().numpy()
        if arm == 'none':
            if not actual.all():
                raise ValueError(f'No mask was overwritten in camera {frame}')
        else:
            with np.load(cache / f'{int(frame)}.npz', allow_pickle=False) as f:
                expected = ~f['dynamic']
            if not np.array_equal(actual, expected):
                raise ValueError(f'YOLO mask was overwritten in camera {frame}')
    return {'camera_count': len(cameras), 'mask_source': arm, 'all_masks_match': True}


def stage_times(run, state, evaluation):
    observations = [json.loads(x) for x in (run / 'flow4d/observations.jsonl').read_text().splitlines()]
    started = [x['wall_time_s'] for x in observations if x['status'] == 'started']
    finished = [x['wall_time_s'] for x in observations if x['status'] == 'completed']
    journal = [json.loads(x) for x in (run / 'causal_trajectory.jsonl').read_text().splitlines()]
    refinement = json.loads((run / 'flow4d/final_refine_manifest.json').read_text())
    if not started or len(started) != len(finished):
        raise ValueError('incomplete mapping timing journal')
    return {'mapping_wall_interval_seconds': max(finished) - min(started), 'mapping_nodes': len(finished),
            'final_refinement_seconds': refinement['seconds'],
            'tracking_host_sum_seconds': sum(x['tracking_seconds'] for x in journal),
            'mapping_wait_host_sum_seconds': sum(x.get('mapping_wait_seconds', 0.) for x in journal),
            'training_process_seconds': state['seconds'], 'all_frame_evaluation_seconds': evaluation['seconds'],
            'gpu_peak_sampled_train_mib': state['peak_gpu_used_mib'],
            'gpu_peak_sampled_evaluation_mib': evaluation['peak_gpu_used_mib'],
            'note': 'wall intervals may overlap and include waits; evaluation is separate'}


def worker(gpu):
    import numpy as np
    if gpu not in ASSIGNMENT:
        raise ValueError('only physical GPUs 0 and 2 are authorized')
    plan = json.loads((ROOT / 'plan.json').read_text())
    if digest(Path(__file__)) != plan['driver_sha256'] or digest(METRICS) != plan['metrics_sha256']:
        raise RuntimeError('driver or evaluation code changed after preparation')
    m = load_module('prior_runner', RUNNER)
    metric = load_module('audited_metrics', METRICS)
    m.SNAP, m.CAMPAIGN, m.GPU, m.verify_source = SOURCE, ROOT, gpu, verify_source
    original_admission = m.admission
    for seq in ASSIGNMENT[gpu]:
        info = plan['scenes'][seq]
        scene, count = info['scene'], info['frames']
        minimum = info['required_free_gpu_mib']
        m.admission = lambda stage, **kw: original_admission(stage, required=minimum)
        for arm in ('none', 'yolo'):
            job = ROOT / 'jobs' / scene / arm
            if (job / 'result.json').exists():
                print('SKIP_COMPLETED', scene, arm, flush=True)
                continue
            try:
                cfg = info['arms'][arm]
                if digest(cfg['config']) != cfg['config_sha256']:
                    raise RuntimeError('configuration changed after preparation')
                cache = Path(info['yolo_cache'])
                cache_receipt = None
                if arm == 'yolo':
                    if not (cache / 'manifest.json').exists():
                        command = [PY, 'scripts/prepare_online_yolo_masks.py', '--config', cfg['config'],
                                   '--output', str(cache), '--weights', str(WEIGHTS),
                                   '--old-cache', info['old_yolo_cache'], '--device', 'cuda:0']
                        print('START_MASK_CACHE', scene, 'GPU', gpu, flush=True)
                        result = m.launch(command, job / 'mask_cache/attempt-001', 'mask_cache')
                        if result['returncode'] != 0:
                            raise RuntimeError(f"mask preparation exited {result['returncode']}")
                    cache_receipt = verify_cache(cache, count)
                train = job / 'train/attempt-001'
                run = train / 'run' / scene
                command = [PY, 'run.py', '--config', cfg['config'], '--seed', '43', '--output', str(train / 'run')]
                print('START_TRAIN', scene, arm, 'GPU', gpu, flush=True)
                state = m.launch(command, train, 'train')
                if state['returncode'] != 0:
                    raise RuntimeError(f"training exited {state['returncode']}")
                valid, details = m.validate_run(run, count)
                if not valid:
                    raise RuntimeError(f'training artifacts invalid: {details}')
                masks = verify_map_masks(run, arm, cache)
                actual = yaml.safe_load((run / 'cfg.yaml').read_text())
                expected = yaml.safe_load(Path(cfg['config']).read_text())
                for value in (actual, expected):
                    value.pop('inherit_from', None)
                    value['data'].pop('output', None)
                if actual != expected:
                    raise RuntimeError('runtime config differs from the prepared experiment')
                evaluated = job / 'evaluation/attempt-001'
                command = [PY, 'scripts/evaluate_full_sequence.py', '--checkpoint', str(run / 'flow4d/flow4d_map.pt'),
                           '--source-run', str(run), '--output', str(evaluated / 'output'), '--device', 'cuda:0',
                           '--pose-source', 'source']
                print('START_EVAL', scene, arm, 'GPU', gpu, flush=True)
                ev = m.launch(command, evaluated, 'own_source')
                if ev['returncode'] != 0:
                    raise RuntimeError(f"evaluation exited {ev['returncode']}")
                path = evaluated / 'output/metrics.json'
                metrics = m.validate_metrics(path, count)
                trajectory = np.loadtxt(run / 'traj/est_poses_full.txt', ndmin=2)
                own_gt = np.loadtxt(run / 'gt_poses.txt', ndmin=2)
                reference_path = Path(info['control_run']) / 'gt_poses.txt'
                if digest(reference_path) != info['control_reference_sha256']:
                    raise RuntimeError('reference GT changed')
                reference = np.loadtxt(reference_path, ndmin=2)
                if own_gt.shape != reference.shape or not np.allclose(own_gt, reference, rtol=0, atol=1e-6):
                    raise RuntimeError('run ground truth differs from control')
                if trajectory.shape != (count, 8) or not np.array_equal(trajectory[:, 0], np.arange(count)):
                    raise RuntimeError('trajectory does not cover every input frame')
                out = {'status': 'complete', 'scene': scene, 'arm': arm, 'frames': count, 'gpu': gpu,
                       'all_frames': m.selection(metrics, set(range(count))),
                       'ate_common_cm': 100 * metric.ate_se3(trajectory[:, 1:4], reference[:, 1:4]),
                       'timing': stage_times(run, state, ev), 'mask_validation': masks,
                       'cache_validation': cache_receipt, 'training_validation': details,
                       'trajectory_sha256': digest(run / 'traj/est_poses_full.txt'),
                       'metrics_sha256': digest(path), 'runtime_config_sha256': digest(run / 'cfg.yaml'),
                       'reference_sha256': digest(reference_path), 'finished_unix': time.time()}
                atomic_json(job / 'result.json', out)
                print('COMPLETE', scene, arm, json.dumps({'psnr': out['all_frames']['psnr_raw'],
                                                          'ate_cm': out['ate_common_cm']}), flush=True)
            except Exception:
                atomic_json(job / 'failure.json', {'status': 'failed', 'gpu': gpu, 'scene': scene, 'arm': arm,
                                                    'timestamp': time.time(), 'traceback': traceback.format_exc()})
                print('FAILED', scene, arm, traceback.format_exc(), flush=True)
    print('WORKER_FINISHED', gpu, flush=True)


def start():
    plan = json.loads((ROOT / 'plan.json').read_text())
    verify_source()
    if digest(Path(__file__)) != plan['driver_sha256']:
        raise RuntimeError('driver changed')
    with (ROOT / 'start.lock').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    launched = []
    for gpu, queue in ASSIGNMENT.items():
        log = ROOT / 'workers' / f'gpu{gpu}.log'
        with log.open('xb') as handle:
            proc = subprocess.Popen([PY, '-u', str(Path(__file__).resolve()), 'worker', str(gpu)],
                                    cwd=str(SOURCE), stdin=subprocess.DEVNULL, stdout=handle,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        launched.append({'gpu': gpu, 'pid': proc.pid, 'scenes': queue, 'log': str(log)})
    atomic_json(ROOT / 'workers.json', {'started_unix': time.time(), 'workers': launched})
    print(json.dumps({'status': 'started', 'workers': launched}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'start', 'worker'))
    parser.add_argument('gpu', nargs='?', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'start':
        start()
    else:
        worker(args.gpu)
