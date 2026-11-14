#!/usr/bin/env python3
"""Run the official DROID-W tracker on the audited BONN and TUM frames.

The upstream repository and other experiments remain untouched. Each attempt
has a separate directory. Gaussian mapping is disabled as in the upstream
configuration, so render metrics are explicitly unavailable.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path('/home/brave/code/baselines-reval/droid-w')
BASE = ROOT.parent
CODE = ROOT / 'code'
PYTHON = ROOT / 'env/bin/python'
CONFIGS = ROOT / 'configuration-manifest-v2.json'
AUDIT = ROOT / 'input-audit.json'
OLD_QUEUE = BASE / 'bonn-parallel-20261109/scheduler-gpu0-20261110/state.json'
OLD_TUM = BASE / 'flow4dgs/recovery-raft-20261109/tum-queue-resume-20261110/state.json'
OTHER_QUEUES = (
    BASE / 'bonn-parallel-20261109/flow4dgs-resume-after-handoff-20261110/state.json',
    BASE / 'monogs-ipc-continue-20261109/queue-state.json',
)
BONN_SCENES = ('balloon', 'balloon2', 'person_tracking', 'person_tracking2',
               'placing_nonobstructing_box', 'placing_nonobstructing_box2',
               'placing_nonobstructing_box3', 'synchronous', 'synchronous2')
GPUS = {
    0: 'GPU-584df79c-21f4-3a25-a711-91c380416c58',
    1: 'GPU-37f32165-c138-0f21-96df-e3848dc0b077',
    2: 'GPU-82581868-5a66-238d-cc36-bfcb3be11214',
    3: 'GPU-8fc4dc2d-d65b-45b7-7119-b75babd79920',
}


def validate_trajectory(rows, count):
    if len(rows) != count:
        raise ValueError(f'expected {count} trajectory frames, got {len(rows)}')
    for index, row in enumerate(rows):
        if len(row) != 8 or not all(math.isfinite(float(value)) for value in row):
            raise ValueError(f'invalid trajectory row {index}')
        if float(row[0]) != index:
            raise ValueError(f'missing or reordered trajectory frame {index}')


def check_tracker_log(path):
    warnings = []
    with Path(path).open(errors='replace') as f:
        for line in f:
            if 'Traceback (most recent call last):' in line:
                raise RuntimeError('official child process reported a traceback; see train.log')
            if 'warning' in line.lower():
                warnings.append(line.strip())
    return warnings


def can_place(dataset, active, free_mib, *, foreign, processes_present=True):
    if foreign or free_mib < 20000 or len(active) >= 2 or (active and not processes_present):
        return False
    if dataset == 'tum':
        return not active
    if dataset != 'bonn':
        return False
    return not active or active == ['bonn']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def entry_for(dataset, sequence, smoke):
    configs = json.loads(CONFIGS.read_text())['configs']
    matches = [e for e in configs if (e['dataset'], e['sequence'], e['smoke']) ==
               (dataset, sequence, smoke)]
    if len(matches) != 1:
        raise ValueError('configuration is missing or ambiguous')
    entry = matches[0]
    if digest(entry['config']) != entry['config_sha256']:
        raise ValueError('benchmark configuration changed after audit')
    matches = [e for e in json.loads(AUDIT.read_text())['results']
               if (e['dataset'], e['sequence']) == (dataset, sequence)]
    if len(matches) != 1:
        raise ValueError('audited input is missing or ambiguous')
    return entry, matches[0]


def evaluate(entry, audit, job, smoke):
    import numpy as np

    sys.path.insert(0, str(BASE / 'evaluator'))
    from metrics import ate_se3

    scene = job / 'output' / entry['scene']
    traj_path = scene / 'traj/est_poses_full.txt'
    gt_path = scene / 'gt_poses.txt'
    native_path = scene / 'traj/metrics_full_traj.txt'
    timer_path = scene / 'timer_summary.csv'
    for path in (traj_path, gt_path, native_path, timer_path):
        if not path.is_file():
            raise RuntimeError(f'official output missing: {path}')
    count = min(entry['max_frames'], audit['frame_count']) if smoke else audit['frame_count']
    estimate = np.atleast_2d(np.loadtxt(traj_path, dtype=np.float64))
    validate_trajectory(estimate, count)
    gt = np.atleast_2d(np.loadtxt(gt_path, dtype=np.float64))
    if gt.shape != (count, 8) or not np.isfinite(gt).all():
        raise ValueError('official ground truth does not cover all frames')
    reference_path = Path(audit['gt_reference'])
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = np.asarray(archive['ground_truth_c2w'], dtype=np.float64)
    if reference.shape != (audit['frame_count'], 4, 4) or not np.isfinite(reference).all():
        raise ValueError('reference GT does not cover the audited sequence')
    manifest = json.loads((reference_path.parent / 'manifest.json').read_text())
    stamps = np.asarray([float(frame['rgb_timestamp']) for frame in manifest['frames'][:count]])
    if len(stamps) != count or not np.allclose(gt[:, 0], stamps, rtol=0, atol=1e-6):
        raise ValueError('output GT timestamps differ from the audited frame order')
    normalized = np.linalg.inv(reference[0]) @ reference[:count]
    if not np.allclose(gt[:, 1:4], normalized[:, :3, 3], rtol=0, atol=1e-5):
        raise ValueError('output GT positions differ from the audited reference')
    ate = ate_se3(estimate[:, 1:4], reference[:count, :3, 3])
    text = native_path.read_text()
    rmse = re.search(r"['\"]rmse['\"]\s*:\s*(?:np\.float64\()?([-+0-9.eE]+)", text)
    scale = re.search(r'^scale:\s*([-+0-9.eE]+)', text, re.MULTILINE)
    if not rmse or not scale:
        raise ValueError('could not read the official Sim(3) trajectory metrics')
    with timer_path.open(newline='') as f:
        timers = list(csv.DictReader(f))
    if not timers:
        raise ValueError('official stage timing file is empty')
    return {
        'method': 'official DROID-W', 'dataset': entry['dataset'],
        'sequence': entry['sequence'], 'frame_count': count,
        'ate_se3_rmse_m': ate, 'ate_se3_reference': str(reference_path),
        'ate_se3_reference_sha256': digest(reference_path),
        'official_ate_sim3_rmse_m': float(rmse.group(1)),
        'official_sim3_scale': float(scale.group(1)),
        'official_sim3_reference': 'official first-frame-normalized ground truth',
        'trajectory_note': 'full trajectory includes post-run non-keyframe pose filling and final global BA',
        'phase_timing_note': 'official host timers may overlap; they are not additive and do not explicitly synchronize CUDA',
        'phase_timers': timers,
    }


def run_job(args):
    entry, audit = entry_for(args.dataset, args.sequence, args.smoke)
    job = Path(args.job).resolve()
    if not job.is_relative_to((ROOT / 'jobs').resolve()):
        raise ValueError('job must live under the DROID-W jobs directory')
    job.mkdir(parents=True, exist_ok=False)
    config = job / 'config.yaml'
    config.write_text('inherit_from: ' + json.dumps(entry['config']) + '\ndata:\n  output: ' +
                      json.dumps(str(job / 'output')) + '\n')
    status = {'state': 'starting', 'dataset': args.dataset, 'sequence': args.sequence,
              'gpu': args.gpu, 'smoke': args.smoke, 'benchmark': not args.smoke,
              'job': str(job), 'upstream_commit': 'c3414af6047d06bafc1a6645d09f23247f3b2cdc',
              'base_config': entry['config'], 'base_config_sha256': entry['config_sha256'],
              'effective_override_sha256': digest(config), 'input_audit_sha256': digest(AUDIT),
              'compatibility_patch_sha256': digest(ROOT / 'compatibility.patch'),
              'environment_freeze_sha256': digest(ROOT / 'env-freeze.txt'),
              'seed': 43, 'mapping_enabled': False,
              'command': [str(PYTHON), '-u', 'run.py', '--config', str(config)]}
    save_json(job / 'status.json', status)
    try:
        env = os.environ.copy()
        env.update({'CUDA_VISIBLE_DEVICES': str(args.gpu), 'OMP_NUM_THREADS': '2',
                    'OPENBLAS_NUM_THREADS': '1', 'MPLBACKEND': 'Agg',
                    'HTTP_PROXY': 'http://127.0.0.1:7890', 'HTTPS_PROXY': 'http://127.0.0.1:7890',
                    'ALL_PROXY': 'http://127.0.0.1:7890'})
        env['LD_LIBRARY_PATH'] = (str(ROOT / 'env/targets/x86_64-linux/lib') + ':' +
                                  str(ROOT / 'env/lib') + ':' + env.get('LD_LIBRARY_PATH', ''))
        status['start_wall_ns'] = time.time_ns()
        start = time.monotonic()
        with (job / 'train.log').open('w') as log:
            proc = subprocess.Popen(status['command'], cwd=CODE, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            status.update(state='running', train_pid=proc.pid)
            save_json(job / 'status.json', status)
            result = proc.wait()
        status.update(exit_code=result, wall_seconds=time.monotonic() - start,
                      end_wall_ns=time.time_ns())
        if result:
            raise RuntimeError(f'official runner exited {result}; see train.log')
        status['runtime_warnings'] = check_tracker_log(job / 'train.log')
        metrics = evaluate(entry, audit, job, args.smoke)
        metrics['wall_seconds'] = status['wall_seconds']
        metrics['wall_time_note'] = 'end-to-end process time, potentially sharing GPU with another BONN job'
        save_json(job / 'metrics.json', metrics)
        status['state'] = 'complete'
        save_json(job / 'status.json', status)
        print('COMPLETE', args.dataset, args.sequence, 'GPU', args.gpu,
              'frames', metrics['frame_count'], 'SE3_ATE_m', metrics['ate_se3_rmse_m'], flush=True)
    except BaseException as exc:
        status.update(state='failed', error=repr(exc), traceback=traceback.format_exc())
        save_json(job / 'status.json', status)
        raise


def descendant(pid, ancestor):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        try:
            stat = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
            pid = int(stat[1])
        except (FileNotFoundError, ValueError, IndexError):
            return False
    return False


def alive(pid):
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def gpu_snapshot():
    cards = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                     '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    snapshot = {}
    for line in cards.splitlines():
        index, identity, free = [part.strip() for part in line.split(',')]
        snapshot[int(index)] = {'uuid': identity, 'free': int(free), 'pids': []}
    if {i: g['uuid'] for i, g in snapshot.items()} != GPUS:
        raise RuntimeError('GPU index/UUID mapping changed')
    by_id = {v['uuid']: v for v in snapshot.values()}
    for line in apps.splitlines():
        fields = [part.strip() for part in line.split(',')]
        if len(fields) == 2 and fields[0] in by_id:
            by_id[fields[0]]['pids'].append(int(fields[1]))
    return snapshot


def load_optional(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def old_queue_has_no_runnable(old):
    if old.get('status') in ('complete', 'blocked', 'complete_with_failures'):
        return True
    if old.get('status') != 'running':
        return False
    failed = set(old.get('failed_methods', {}))
    if any(method not in failed for method in old.get('smokes_pending', [])):
        return False
    smoked = set(old.get('smokes_passed', [])) - failed
    if not smoked.issubset({'monogs', 'splatam', 'flow4dgs', '4dgs'}):
        return False
    accounted = {(item.get('method'), item.get('sequence'))
                 for item in old.get('completed', []) + old.get('active', [])
                 if not item.get('smoke', False)}
    return all((method, scene) in accounted for method in smoked for scene in BONN_SCENES)


def resources(state):
    old = load_optional(OLD_QUEUE)
    tum = load_optional(OLD_TUM)
    if old is None or tum is None:
        raise RuntimeError('cannot verify existing experiment queue state')
    mapping = load_optional(ROOT / 'mapping-queue-state.json') or {}
    out = gpu_snapshot()
    for gpu, card in out.items():
        own = [x for x in state['active'] if x['gpu'] == gpu]
        other = [x for x in old.get('active', []) if x['gpu'] == gpu]
        mapper = [x for x in mapping.get('active', []) if x['gpu'] == gpu]
        active = [x['dataset'] for x in own + mapper] + ['bonn' for _ in other]
        if gpu == 3 and tum.get('status') == 'running':
            active.append('tum')
        owners = [x['pid'] for x in own + mapper + other]
        foreign = any(not any(descendant(pid, owner) for owner in owners) for pid in card['pids'])
        card.update(active=active, foreign=foreign)
    independent_queues = [load_optional(path) for path in OTHER_QUEUES]
    others_done = all(q and q.get('status') == 'complete' for q in independent_queues)
    tum_ready = old_queue_has_no_runnable(old) and others_done
    return out, tum_ready


def queue():
    state_path = ROOT / 'queue-state.json'
    lock_path = ROOT / 'queue.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load_optional(state_path)
        if state is None:
            entries = json.loads(CONFIGS.read_text())['configs']
            state = {'status': 'running', 'pending': [
                {'dataset': e['dataset'], 'sequence': e['sequence'], 'attempt': 0}
                for e in entries if not e['smoke']], 'active': [], 'completed': [], 'failed': []}
        state['status'] = 'running'
        state['supervisor_pid'] = os.getpid()
        save_json(state_path, state)
        while state['pending'] or state['active']:
            for item in list(state['active']):
                if alive(item['pid']):
                    continue
                result = load_optional(Path(item['job']) / 'status.json')
                state['active'].remove(item)
                if result and result.get('state') == 'complete' and (Path(item['job']) / 'metrics.json').is_file():
                    state['completed'].append(item)
                    print('FINISHED', item, flush=True)
                else:
                    failure = dict(item, error=(result or {}).get('error', 'runner disappeared before writing status'))
                    if item['attempt'] < 3:
                        state['pending'].append({'dataset': item['dataset'], 'sequence': item['sequence'],
                                                 'attempt': item['attempt']})
                        failure['retry_scheduled'] = True
                    else:
                        failure['retry_scheduled'] = False
                    state['failed'].append(failure)
                    print('FAILED', failure, flush=True)
                save_json(state_path, state)
            cards, tum_ready = resources(state)
            for item in list(state['pending']):
                if item['dataset'] == 'tum' and not tum_ready:
                    continue
                candidates = [(len(card['active']), -card['free'], gpu)
                              for gpu, card in cards.items()
                              if can_place(item['dataset'], card['active'], card['free'],
                                           foreign=card['foreign'], processes_present=bool(card['pids']))]
                if not candidates:
                    continue
                _, _, gpu = min(candidates)
                run_id = uuid.uuid4().hex[:12]
                job = ROOT / 'jobs' / f"{item['dataset']}-{item['sequence']}-{run_id}"
                command = [str(PYTHON), str(Path(__file__).resolve()), 'job', '--dataset', item['dataset'],
                           '--sequence', item['sequence'], '--gpu', str(gpu), '--job', str(job)]
                proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True)
                active = dict(item, attempt=item['attempt'] + 1, gpu=gpu, pid=proc.pid, job=str(job),
                              free_mib_at_dispatch=cards[gpu]['free'],
                              cotenant_types=list(cards[gpu]['active']), gpu_pids=list(cards[gpu]['pids']))
                state['active'].append(active)
                state['pending'].remove(item)
                cards[gpu]['active'].append(item['dataset'])
                save_json(state_path, state)
                print('STARTED', active, flush=True)
            if state['pending'] or state['active']:
                time.sleep(15)
        terminal_failures = [f for f in state['failed'] if not f['retry_scheduled']]
        state['status'] = 'complete_with_failures' if terminal_failures else 'complete'
        save_json(state_path, state)
        print('QUEUE', state['status'], 'completed', len(state['completed']),
              'terminal_failures', len(terminal_failures), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('job')
    run.add_argument('--dataset', choices=('bonn', 'tum'), required=True)
    run.add_argument('--sequence', required=True)
    run.add_argument('--gpu', type=int, choices=tuple(GPUS), required=True)
    run.add_argument('--job', required=True)
    run.add_argument('--smoke', action='store_true')
    sub.add_parser('queue')
    args = parser.parse_args()
    if args.action == 'job':
        run_job(args)
    else:
        queue()


if __name__ == '__main__':
    main()
