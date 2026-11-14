#!/usr/bin/env python3
"""Run paired, independently tracked TUM U-only experiments on the 5090.

Uses each completed support-enabled run as its control.  It reuses the sealed
source, input, seed and optimization settings, changing only the two Motion
Support switches and the output directory.  Never resumes or overwrites an
attempt, and never stops foreign processes.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import yaml

HOME = Path.home()
LIVE = HOME / 'code/Flow-Droid-live-runs/brave'
RUNNER = LIVE / 'motion-20261103/runner.py'
COMPAT = LIVE / 'motion-20261103/compat'
ROOT = LIVE / 'online-uonly-tum-20261111'
METRICS = HOME / 'code/baselines-reval/evaluator/metrics.py'
METRICS_SHA256 = '54e9d005399486f8d124c157924aaaebdd142559347f1a96ac9de85d6371d5fa'
ASSIGNMENT = {
    0: ['sitting_xyz'],
    1: ['walking_rpy'],
    2: ['sitting_rpy', 'walking_static'],
    3: ['walking_xyz', 'sitting_static'],
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalized(config):
    config = copy.deepcopy(config)
    config.pop('inherit_from', None)
    config['data'].pop('output', None)
    return config


def main_prepare(sources):
    m = load_module('motion_runner', RUNNER)
    seal = m.verify_source()
    if m.sha256(METRICS) != METRICS_SHA256:
        raise RuntimeError('common ATE evaluator differs from the audited version')
    if not (COMPAT / 'sitecustomize.py').is_file():
        raise RuntimeError('evaluation compatibility shim is absent')
    if ROOT.exists():
        raise FileExistsError(f'campaign already exists: {ROOT}')
    expected = {x for queue in ASSIGNMENT.values() for x in queue}
    if len(sources) != len(expected) or {x['sequence'] for x in sources} != expected:
        raise ValueError('source sequences must cover the six TUM sequences exactly')
    checks = []
    for item in sources:
        seq = item['sequence']
        scene = 'freiburg3_' + seq
        attempt = Path(item['job'])
        run = attempt / 'run' / scene
        cfg_path = run / 'cfg.yaml'
        cfg = yaml.safe_load(cfg_path.read_text())
        old = cfg['mapping']['flow4d']
        if (cfg['scene'] != scene or cfg['setup_seed'] != 43 or
                cfg['stride'] != 1 or cfg['max_frames'] != -1 or
                old.get('nonrigid_evidence') is not True or
                old.get('temporal_motion_support') is not True or
                not Path(cfg['data']['input_folder']).is_dir()):
            raise ValueError(f'unexpected control configuration: {scene}')
        state = json.loads((attempt / 'worker_state.json').read_text())
        if state.get('returncode') != 0:
            raise ValueError(f'control train did not complete: {scene}')
        valid, detail = m.validate_run(run, item['frames'])
        if not valid:
            raise ValueError(f'invalid control run: {scene}: {detail}')
        source = Path(json.loads((attempt / 'job.json').read_text())['cwd'])
        previous_snap = m.SNAP
        m.SNAP = source
        try:
            verified = m.verify_source()
        finally:
            m.SNAP = previous_snap
        peak = state.get('peak_gpu_used_mib')
        if not isinstance(peak, int) or peak <= 0:
            raise ValueError(f'control peak GPU memory unavailable: {scene}')
        new_cfg = copy.deepcopy(cfg)
        new_cfg.pop('inherit_from', None)
        new_cfg['mapping']['flow4d']['nonrigid_evidence'] = False
        new_cfg['mapping']['flow4d']['temporal_motion_support'] = False
        new_cfg['data']['output'] = str(ROOT / 'jobs' / scene / 'train/attempt-001/run')
        expected_cfg = normalized(cfg)
        expected_cfg['mapping']['flow4d']['nonrigid_evidence'] = False
        expected_cfg['mapping']['flow4d']['temporal_motion_support'] = False
        if normalized(new_cfg) != expected_cfg:
            raise AssertionError(f'unintended configuration change: {scene}')
        checks.append((item, run, cfg_path, cfg, new_cfg, peak, detail, verified))

    ROOT.mkdir()
    (ROOT / 'jobs').mkdir()
    (ROOT / 'workers').mkdir()
    (ROOT / 'compat').symlink_to(COMPAT, target_is_directory=True)
    shutil.copyfile(Path(__file__).resolve(), ROOT / 'campaign.py')
    scenes = {}
    for item, run, cfg_path, cfg, new_cfg, peak, detail, verified in checks:
        seq = item['sequence']
        scene = 'freiburg3_' + seq
        job_root = ROOT / 'jobs' / scene
        job_root.mkdir()
        config_path = job_root / 'u_only.yaml'
        config_path.write_text(yaml.safe_dump(new_cfg, sort_keys=True))
        scenes[seq] = {
            'scene': scene, 'frames': item['frames'],
            'control_attempt': item['job'], 'control_run': str(run),
            'control_cfg_sha256': m.sha256(cfg_path),
            'control_trajectory_sha256': m.sha256(run / 'traj/est_poses_full.txt'),
            'control_reference_sha256': m.sha256(run / 'gt_poses.txt'),
            'u_only_cfg': str(config_path), 'u_only_cfg_sha256': m.sha256(config_path),
            'control_peak_gpu_mib': peak, 'required_free_gpu_mib': max(20330, peak + 4096),
            'control_validation': detail, 'source_seal_verified': verified,
            'scientific_config_changes': ['mapping.flow4d.nonrigid_evidence',
                                          'mapping.flow4d.temporal_motion_support'],
            'provenance_config_changes': ['inherit_from removed after resolution', 'data.output'],
        }
    plan = {'created_unix': time.time(), 'purpose': 'independent-track U-only versus existing support control',
            'seed': 43, 'snapshot': str(m.SNAP), 'source_seal': seal,
            'metrics_sha256': METRICS_SHA256, 'assignment': ASSIGNMENT, 'scenes': scenes,
            'fixed_trajectory_results_untouched': True,
            'driver_sha256': m.sha256(ROOT / 'campaign.py')}
    m.write_json(ROOT / 'plan.json', plan)
    print(json.dumps({'status': 'prepared', 'root': str(ROOT), 'assignment': ASSIGNMENT,
                      'sequences': list(scenes), 'source_seal': seal}, ensure_ascii=False), flush=True)


def main_start():
    m = load_module('motion_runner', RUNNER)
    plan = json.loads((ROOT / 'plan.json').read_text())
    if m.sha256(ROOT / 'campaign.py') != plan['driver_sha256']:
        raise RuntimeError('campaign driver changed after preflight')
    with (ROOT / 'start.lock').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    workers = []
    for gpu, queue in ASSIGNMENT.items():
        log_path = ROOT / 'workers' / f'gpu{gpu}.log'
        with log_path.open('xb') as handle:
            proc = subprocess.Popen([m.PY, '-u', str(ROOT / 'campaign.py'), 'worker', str(gpu)],
                                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=str(m.SNAP))
        workers.append({'gpu': gpu, 'pid': proc.pid, 'sequences': queue, 'log': str(log_path)})
        m.write_json(ROOT / 'workers' / f'gpu{gpu}.launch.json', workers[-1])
    m.write_json(ROOT / 'workers.json', {'started_unix': time.time(), 'workers': workers})
    print(json.dumps({'status': 'started', 'root': str(ROOT), 'workers': workers}), flush=True)


def main_worker(gpu):
    import numpy as np
    m = load_module('motion_runner', RUNNER)
    metric = load_module('audited_metrics', METRICS)
    plan = json.loads((ROOT / 'plan.json').read_text())
    m.CAMPAIGN = ROOT
    m.GPU = gpu
    os.chdir(m.SNAP)
    for seq in ASSIGNMENT[gpu]:
        x = plan['scenes'][seq]
        scene, count = x['scene'], x['frames']
        job_root = ROOT / 'jobs' / scene
        try:
            if m.sha256(x['u_only_cfg']) != x['u_only_cfg_sha256']:
                raise RuntimeError('U-only configuration changed since preflight')
            minimum = x['required_free_gpu_mib']
            original_admission = m.admission
            m.admission = lambda stage, **kw: original_admission(stage, required=minimum)
            train = job_root / 'train/attempt-001'
            run = train / 'run' / scene
            command = [m.PY, 'run.py', '--config', x['u_only_cfg'], '--seed', '43',
                       '--output', str(train / 'run')]
            print('START_TRAIN', scene, 'GPU', gpu, flush=True)
            state = m.launch(command, train, 'train')
            if state['returncode'] != 0:
                raise RuntimeError(f'train exited {state["returncode"]}')
            valid, details = m.validate_run(run, count)
            if not valid:
                raise RuntimeError(f'training validation failed: {details}')
            control = yaml.safe_load((Path(x['control_run']) / 'cfg.yaml').read_text())
            actual = yaml.safe_load((run / 'cfg.yaml').read_text())
            expected = normalized(control)
            expected['mapping']['flow4d']['nonrigid_evidence'] = False
            expected['mapping']['flow4d']['temporal_motion_support'] = False
            if normalized(actual) != expected:
                raise RuntimeError('actual runtime config differs from control beyond intended switches')
            evaluated = job_root / 'own_source/attempt-001'
            command = [m.PY, 'scripts/evaluate_full_sequence.py', '--checkpoint',
                       str(run / 'flow4d/flow4d_map.pt'), '--source-run', str(run),
                       '--output', str(evaluated / 'output'), '--device', 'cuda:0',
                       '--pose-source', 'source']
            print('START_EVAL', scene, 'GPU', gpu, flush=True)
            ev = m.launch(command, evaluated, 'own_source')
            if ev['returncode'] != 0:
                raise RuntimeError(f'evaluation exited {ev["returncode"]}')
            metric_path = evaluated / 'output/metrics.json'
            metrics = m.validate_metrics(metric_path, count)
            trajectory = np.loadtxt(run / 'traj/est_poses_full.txt', ndmin=2)
            own_gt = np.loadtxt(run / 'gt_poses.txt', ndmin=2)
            reference = np.loadtxt(Path(x['control_run']) / 'gt_poses.txt', ndmin=2)
            if own_gt.shape != reference.shape or not np.allclose(own_gt, reference, rtol=0, atol=1e-6):
                raise RuntimeError('new ground truth does not match support control')
            if trajectory.shape != (count, 8) or not np.array_equal(trajectory[:, 0], np.arange(count)):
                raise RuntimeError('new trajectory does not cover every frame')
            ate_cm = 100.0 * metric.ate_se3(trajectory[:, 1:4], reference[:, 1:4])
            result = {'status': 'complete', 'sequence': seq, 'frames': count,
                      'all_frames': m.selection(metrics, set(range(count))), 'ate_common_cm': ate_cm,
                      'ate_reference': str(Path(x['control_run']) / 'gt_poses.txt'),
                      'ate_reference_sha256': x['control_reference_sha256'],
                      'train': str(train), 'evaluation': str(evaluated),
                      'train_seconds': state['seconds'], 'evaluation_seconds': ev['seconds'],
                      'trajectory_sha256': m.sha256(run / 'traj/est_poses_full.txt'),
                      'metrics_sha256': m.sha256(metric_path), 'runtime_config_sha256': m.sha256(run / 'cfg.yaml'),
                      'control_cfg_sha256': x['control_cfg_sha256'], 'validation': details,
                      'gpu': gpu, 'finished_unix': time.time(),
                      'protocol': 'independent online tracking, all-frame own-source evaluation; aligned SE(3) ATE'}
            m.write_json(job_root / 'result.json', result)
            print('COMPLETE', json.dumps({'scene': scene, 'gpu': gpu, 'ate_cm': ate_cm,
                                          'psnr_valid': result['all_frames']['psnr_raw']}), flush=True)
        except Exception:
            failure = {'status': 'failed', 'sequence': seq, 'gpu': gpu,
                       'timestamp': time.time(), 'traceback': traceback.format_exc()}
            m.write_json(job_root / 'failure.json', failure)
            print('FAILED', scene, failure['traceback'], flush=True)
        finally:
            m.admission = original_admission if 'original_admission' in locals() else m.admission
    print('WORKER_FINISHED', gpu, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'start', 'worker'))
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if args.action == 'prepare':
        main_prepare(json.loads(args.argument))
    elif args.action == 'start':
        main_start()
    else:
        main_worker(int(args.argument))
