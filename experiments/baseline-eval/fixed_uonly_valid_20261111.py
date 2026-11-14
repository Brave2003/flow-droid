#!/usr/bin/env python3
"""Re-run six fixed-trajectory TUM U-only masks without treating unknown U as motion.

Each 5090 runs at most one TUM job. Existing online jobs and their queues finish
before these workers request their GPUs. A real-data five-view smoke test gates
all six replays. Existing runs and source snapshots are never modified.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

import numpy as np
import yaml

HOME = Path.home()
LIVE = HOME / 'code/Flow-Droid-live-runs/brave'
ROOT = LIVE / 'mask-source-u-only-valid-20261111'
ONLINE = LIVE / 'online-uonly-tum-20261111'
RUNNER = LIVE / 'motion-20261103/runner.py'
SNAP = HOME / 'code/Flow-Droid-run-snapshots/brave/u-only-valid-20261111'
ORIG = LIVE / 'mask-source-20261105-tum/scientific'
RECOVERY = LIVE / 'mask-source-20261105-rpy-recovery'
RESTART = LIVE / 'mask-source-20261105-tum-restart'
ASSIGNMENT = {
    0: ['sitting_static', 'sitting_rpy'],
    1: ['walking_static', 'walking_rpy'],
    2: ['sitting_xyz'],
    3: ['walking_xyz'],
}


def load_runner(gpu=None):
    spec = importlib.util.spec_from_file_location('motion_runner', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SNAP = SNAP
    module.CAMPAIGN = ROOT
    if gpu is not None:
        module.GPU = gpu
    original_admission = module.admission
    module.admission = lambda phase, **kw: original_admission(phase, required=20000, sleep_seconds=20)
    module.verify_source = lambda: verify_source(module)
    return module


def verify_source(m):
    plan = json.loads((ROOT / 'plan.json').read_text())
    if m.sha256(ROOT / 'campaign.py') != plan['campaign_sha256']:
        raise RuntimeError('campaign driver changed after preflight')
    for name, digest in plan['source_files'].items():
        if m.sha256(SNAP / name) != digest:
            raise RuntimeError(f'replay source changed after preflight: {name}')
    return {'snapshot': str(SNAP), 'verified_files': len(plan['source_files'])}


def prep_paths(seq):
    scene = 'freiburg3_' + seq
    pre = (RECOVERY if seq.endswith('rpy') else ORIG) / scene / 'prepare'
    support_root = RECOVERY if seq.endswith('rpy') else RESTART if seq == 'walking_xyz' else ORIG
    return scene, pre, support_root / scene / 'u_support/status.json'


def main_prepare():
    m = load_runner()
    if ROOT.exists():
        raise FileExistsError(f'refusing to overwrite campaign {ROOT}')
    files = sorted([p for subtree in ('src', 'scripts') for p in (SNAP / subtree).rglob('*.py')]
                   + [SNAP / 'smoke_replay.py'])
    source_files = {str(p.relative_to(SNAP)): m.sha256(p) for p in files}
    if not (SNAP / 'tests/test_u_only_unknown.py').is_file():
        raise FileNotFoundError('corrected-mask regression test is missing')
    scenarios = {}
    for seq in [s for values in ASSIGNMENT.values() for s in values]:
        scene, pre, support_status = prep_paths(seq)
        manifest = json.loads((pre / 'shared/manifest.json').read_text())
        video, cfg = pre / 'shared/video.npz', pre / 'replay_cfg.yaml'
        trajectory = Path(manifest['source_trajectory']['path'])
        if m.sha256(video) != manifest['output_video']['sha256']:
            raise RuntimeError(f'prepared archive hash mismatch: {seq}')
        if m.sha256(trajectory) != manifest['source_trajectory']['sha256']:
            raise RuntimeError(f'source trajectory hash mismatch: {seq}')
        support = json.loads(support_status.read_text())
        if support['state'] != 'complete':
            raise RuntimeError(f'fixed-trajectory support control incomplete: {seq}')
        command = support['phases']['replay']['command']
        def argument(name):
            return command[command.index(name) + 1]
        if (Path(argument('--video')).resolve() != video.resolve()
                or Path(argument('--config')).resolve() != cfg.resolve()
                or m.sha256(argument('--pose-provenance')) != m.sha256(trajectory)
                or argument('--seed') != '43' or argument('--refine-iterations') != '4500'):
            raise RuntimeError(f'support control did not use matching replay inputs: {seq}')
        config = yaml.safe_load(cfg.read_text())
        opts = config['mapping']['flow4d']
        if (opts['observation_stride'] != 0 or opts['init_iterations'] != 1050
                or opts['iterations'] != 50 or opts['refine_iterations'] != 4500
                or any(opts.get(k, 0) for k in ('pose_window', 'prebirth_pose_iterations',
                                                'geometric_pose_window', 'pose_feedback'))
                or not Path(config['data']['input_folder']).is_dir()):
            raise RuntimeError(f'unexpected replay configuration: {seq}')
        ids = manifest['frame_ids']
        horizon = manifest['time_horizon_frames']
        if not ids or ids != sorted(set(ids)) or ids[-1] >= horizon:
            raise RuntimeError(f'invalid prepared observation frame IDs: {seq}')
        scenarios[seq] = {'scene': scene, 'video': str(video), 'video_sha256': m.sha256(video),
                          'config': str(cfg), 'config_sha256': m.sha256(cfg),
                          'source_trajectory': str(trajectory), 'trajectory_sha256': m.sha256(trajectory),
                          'prepared_manifest': str(pre / 'shared/manifest.json'),
                          'prepared_manifest_sha256': m.sha256(pre / 'shared/manifest.json'),
                          'support_status': str(support_status), 'support_status_sha256': m.sha256(support_status),
                          'frame_ids': ids, 'time_horizon_frames': horizon}
    ROOT.mkdir()
    (ROOT / 'workers').mkdir()
    (ROOT / 'scientific').mkdir()
    (ROOT / 'compat').symlink_to(LIVE / 'motion-20261103/compat', target_is_directory=True)
    shutil.copyfile(Path(__file__).resolve(), ROOT / 'campaign.py')
    plan = {'purpose': 'fixed-input replay U-only; finite U threshold, unknown U unclassified',
            'created_unix': time.time(), 'snapshot': str(SNAP), 'source_files': source_files,
            'campaign_sha256': m.sha256(ROOT / 'campaign.py'), 'assignment': ASSIGNMENT,
            'seed': 43, 'scenes': scenarios, 'online_campaign': str(ONLINE),
            'gpu_admission': 'wait for same-GPU online queue and require no compute processes and 20000 MiB free',
            'support_control_reused': True, 'original_legacy_u_only_result': 'retained but invalid as pure U-only'}
    m.write_json(ROOT / 'plan.json', plan)
    print(json.dumps({'status': 'prepared', 'root': str(ROOT),
                      'verified_source_files': len(source_files), 'assignment': ASSIGNMENT}), flush=True)


def wait_online(gpu):
    path = ONLINE / 'workers' / f'gpu{gpu}.log'
    while True:
        text = path.read_text() if path.exists() else ''
        if f'WORKER_FINISHED {gpu}' in text:
            return
        time.sleep(20)


def check_inputs(m, x):
    for name, digest in [('video', 'video_sha256'), ('config', 'config_sha256'),
                         ('source_trajectory', 'trajectory_sha256'),
                         ('prepared_manifest', 'prepared_manifest_sha256'),
                         ('support_status', 'support_status_sha256')]:
        if m.sha256(x[name]) != x[digest]:
            raise RuntimeError(f'input changed after preflight: {name}')


def replay_command(m, x, run, video, config, *, smoke=False):
    return [m.PY, 'smoke_replay.py' if smoke else 'scripts/replay_flow4d.py',
            '--config', str(config), '--video', str(video), '--output', str(run),
            '--device', 'cuda:0', '--seed', '43', '--refine-iterations', '5' if smoke else '4500',
            '--time-horizon-frames', str(x['time_horizon_frames']),
            '--pose-provenance', x['source_trajectory'], '--mask-source', 'u_only']


def evaluated_replay(m, x, job, *, smoke=False):
    run = job / 'run'
    video, config = Path(x['video']), Path(x['config'])
    ids = x['frame_ids']
    if smoke:
        ids = ids[:5]
        video, config = job / 'smoke_video.npz', job / 'smoke_cfg.yaml'
        with np.load(x['video'], allow_pickle=False) as source:
            np.savez_compressed(video, **{key: source[key][:5] for key in source.files})
        cfg = yaml.safe_load(Path(x['config']).read_text())
        cfg['mapping']['flow4d'].update(init_iterations=5, iterations=2, refine_iterations=5)
        config.write_text(yaml.safe_dump(cfg, sort_keys=True))
        (job / 'smoke_frame_ids.json').write_text(json.dumps(ids))
    train = m.launch(replay_command(m, x, run, video, config, smoke=smoke), job / 'replay', 'replay')
    if train['returncode'] != 0:
        raise RuntimeError(f'replay failed: {train["returncode"]}; see {job / "replay/worker.log"}')
    manifest = json.loads((run / 'replay_manifest.json').read_text())
    if manifest['replayed_frame_ids'] != ids or manifest['mask_source'] != 'u_only':
        raise RuntimeError('replay output does not match prepared observations')
    effective = yaml.safe_load((run / 'cfg.yaml').read_text())['mapping']['flow4d']
    if (effective['nonrigid_evidence'] or effective['temporal_motion_support']
            or not effective['flow_validity_masking'] or effective['mask_source'] != 'u_only'):
        raise RuntimeError('U-only replay changed motion-support or flow-validity switches')
    (run / 'traj').mkdir(exist_ok=True)
    dest = run / 'traj/est_poses_full.txt'
    shutil.copyfile(x['source_trajectory'], dest)
    if m.sha256(dest) != x['trajectory_sha256']:
        raise RuntimeError('inherited trajectory copy mismatch')
    command = [m.PY, 'scripts/evaluate_full_sequence.py', '--checkpoint',
               str(run / 'flow4d/flow4d_map.pt'), '--source-run', str(run),
               '--output', str(job / 'evaluation'), '--device', 'cuda:0', '--pose-source', 'source']
    if smoke:
        command += ['--frame-ids', str(job / 'smoke_frame_ids.json')]
    ev = m.launch(command, job / 'eval', 'own_source')
    if ev['returncode'] != 0:
        raise RuntimeError(f'evaluation failed: {ev["returncode"]}; see {job / "eval/worker.log"}')
    metrics_path = job / 'evaluation/metrics.json'
    report = json.loads(metrics_path.read_text()) if smoke else m.validate_metrics(metrics_path, x['time_horizon_frames'])
    if report['pose_source'] != 'source' or report['training_frame_ids'] != ids:
        raise RuntimeError('evaluation did not inherit source trajectory or replay observation IDs')
    if smoke and [f['frame_id'] for f in report['frames']] != ids:
        raise RuntimeError('smoke evaluation did not cover its selected frames')
    fractions = json.loads((run / 'flow4d/after_refine/metrics.json').read_text())['frames']
    by_frame = {int(f['frame_id']): f['dynamic_candidate_fraction'] for f in fractions}
    with np.load(video, allow_pickle=False) as archive:
        u = archive['uncertainties']
        expected_ids = [int(t) for t in archive['timestamps']]
        if expected_ids != ids or set(by_frame) != set(ids):
            raise RuntimeError('uncertainty/candidate observation IDs mismatch')
        expected = (np.isfinite(u) & (u > .7)).mean(axis=(1, 2))
        max_error = max(abs(float(fraction) - by_frame[frame]) for frame, fraction in zip(ids, expected))
        unknown_pixels = int((~np.isfinite(u)).sum())
    if max_error > 1e-6:
        raise RuntimeError(f'unknown U still affects dynamic candidates: max error {max_error}')
    return {'status': 'complete', 'scene': x['scene'], 'gpu': m.GPU, 'smoke': smoke,
            'train_seconds': train['seconds'], 'eval_seconds': ev['seconds'],
            'train_peak_gpu_mib': train['peak_gpu_used_mib'], 'eval_peak_gpu_mib': ev['peak_gpu_used_mib'],
            'foreign_gpu_pids': sorted(set(train['foreign_gpu_pids'] + ev['foreign_gpu_pids'])),
            'all_frames': m.selection(report, set(ids if smoke else range(x['time_horizon_frames']))),
            'unknown_pixels': unknown_pixels, 'max_candidate_fraction_error': max_error,
            'input_trajectory_sha256': x['trajectory_sha256'], 'metrics_sha256': m.sha256(metrics_path),
            'replay_manifest_sha256': m.sha256(run / 'replay_manifest.json'),
            'phase_seconds': manifest.get('phase_seconds'), 'finished_unix': time.time(),
            'ate': 'inherited from support-enabled source trajectory; tracker was not run'}


def run_smoke(m, plan):
    x = plan['scenes']['sitting_static']
    check_inputs(m, x)
    job = ROOT / 'smoke'
    job.mkdir()
    result = evaluated_replay(m, x, job, smoke=True)
    log = (job / 'replay/worker.log').read_text()
    observations = [(int(a), int(b), int(c)) for a, b, c in re.findall(
        r'U_MASK frame=(\d+) dynamic_pixels=(\d+) unknown_pixels=(\d+)', log)]
    if len(observations) != 5 or not any(unknown > 0 for _, _, unknown in observations):
        raise RuntimeError('smoke did not exercise unknown pixels in all five actual observations')
    if any(dynamic for _, dynamic, _ in observations):
        raise RuntimeError('sitting-static smoke incorrectly classified an unknown as motion')
    result['camera_mask_checks'] = observations
    m.write_json(ROOT / 'smoke_pass.json', result)
    print('SMOKE_PASS', json.dumps(result), flush=True)


def worker(gpu):
    m = load_runner(gpu)
    plan = json.loads((ROOT / 'plan.json').read_text())
    try:
        verify_source(m)
        wait_online(gpu)
        if gpu == 0:
            try:
                run_smoke(m, plan)
            except BaseException:
                m.write_json(ROOT / 'smoke_failed.json', {'traceback': traceback.format_exc(), 'time': time.time()})
                raise
        else:
            while not (ROOT / 'smoke_pass.json').exists():
                if (ROOT / 'smoke_failed.json').exists():
                    raise RuntimeError('five-view real-data smoke failed; no full replay started')
                time.sleep(20)
        for seq in ASSIGNMENT[gpu]:
            x = plan['scenes'][seq]
            job = ROOT / 'scientific' / x['scene']
            try:
                check_inputs(m, x)
                job.mkdir()
                print('START', seq, 'GPU', gpu, flush=True)
                result = evaluated_replay(m, x, job)
                m.write_json(job / 'result.json', result)
                print('COMPLETE', json.dumps(result), flush=True)
            except BaseException:
                job.mkdir(exist_ok=True)
                m.write_json(job / 'failure.json', {'scene': x['scene'], 'gpu': gpu,
                                                     'time': time.time(), 'traceback': traceback.format_exc()})
                print('FAILED', seq, traceback.format_exc(), flush=True)
        print('WORKER_FINISHED', gpu, flush=True)
    except BaseException:
        m.write_json(ROOT / 'workers' / f'gpu{gpu}.failure.json', {'gpu': gpu,
                     'time': time.time(), 'traceback': traceback.format_exc()})
        raise


def main_start():
    m = load_runner()
    verify_source(m)
    with (ROOT / 'start.lock').open('x') as lock:
        lock.write(str(os.getpid()) + '\n')
    workers = []
    for gpu, scenes in ASSIGNMENT.items():
        log = ROOT / 'workers' / f'gpu{gpu}.log'
        with log.open('xb') as output:
            proc = subprocess.Popen([m.PY, '-u', str(ROOT / 'campaign.py'), 'worker', str(gpu)],
                                    cwd=str(SNAP), stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        workers.append({'gpu': gpu, 'pid': proc.pid, 'scenes': scenes, 'log': str(log)})
    m.write_json(ROOT / 'workers.json', {'started_unix': time.time(), 'workers': workers})
    print(json.dumps({'status': 'queued_behind_online_runs', 'workers': workers}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'start', 'worker'))
    parser.add_argument('gpu', nargs='?', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        main_prepare()
    elif args.action == 'start':
        main_start()
    else:
        worker(args.gpu)
