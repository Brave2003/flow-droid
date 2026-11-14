#!/usr/bin/env python3
"""Continue MonoGS BONN runs without discarding CUDA IPC warnings."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from monogs_retry import run_attempts

BASE = Path('/home/brave/code/baselines-reval')
ROOT = BASE / 'monogs-ipc-continue-20261109'
sys.path.insert(0, str(BASE / 'evaluator'))
from schedule_bonn_parallel import alive, descendant, gpus, verify_receipt

SCENES = ('synchronous', 'synchronous2', 'balloon', 'balloon2', 'person_tracking',
          'person_tracking2', 'placing_nonobstructing_box',
          'placing_nonobstructing_box2', 'placing_nonobstructing_box3')
FLOW_OWNER = 150416
MAX_ATTEMPTS = 3


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seal_sources():
    candidate = BASE / 'bonn-candidates/monogs'
    reference = BASE / 'monogs/runs/tum60-85158f25'
    files = [Path(__file__).resolve(), ROOT / 'monogs_retry.py', ROOT / 'runner.py',
             ROOT / 'warning-policy.patch', ROOT / 'smoke-validation.json',
             BASE / 'evaluator/schedule_bonn_parallel.py',
             candidate / 'alignment-validation-20261109.json',
             candidate / 'post-audit-adapter-20261109-verified.patch',
             candidate / 'degenerate-ate-20261109.patch', candidate / 'env-freeze-20261109.txt']
    files += [BASE / 'evaluator' / name for name in ('evaluate.py', 'metrics.py', 'common_grid.py')]
    files += [reference / name for name in ('launch.sh', 'summarize_timing.py', 'validate_manifest.py')]
    files += [p for p in (candidate / 'code').rglob('*') if p.is_file() and not p.is_symlink()
              and '.git' not in p.parts and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.yaml', '.yml', '.sh', '.cu', '.cpp', '.h', '.cuh')]
    for scene in SCENES:
        files.append(candidate / 'configs' / (scene + '.yaml'))
        data = Path.home() / 'code/Flow-Droid-data/BONN' / ('rgbd_bonn_' + scene)
        files.extend(data / name for name in ('rgb.txt', 'depth.txt', 'groundtruth.txt'))
    return {str(p): digest(p) for p in sorted(set(files))}


def check_seal(seal):
    for path, expected in seal.items():
        if digest(path) != expected:
            raise RuntimeError(f'sealed source or input changed: {path}')


def event(kind, **fields):
    with (ROOT / 'queue-events.jsonl').open('a') as f:
        f.write(json.dumps({'event': kind, 'wall_ns': time.time_ns(), **fields}) + '\n')


def state(status, **fields):
    data = {'status': status, 'completed': completed, 'failed': failed, **fields}
    tmp = ROOT / 'queue-state.json.tmp'
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, ROOT / 'queue-state.json')


def gpu_ready(exclusive):
    gpu = gpus()[3]
    if gpu['free_mib'] < 20000:
        return False
    if not gpu['pids']:
        return True
    if exclusive or not alive(FLOW_OWNER, 'tum_queue_recovery.py'):
        return False
    return all(descendant(pid, FLOW_OWNER) for pid in gpu['pids'])


def job_from_log(log):
    if not log.is_file():
        return None
    lines = [x.split('=', 1)[1] for x in log.read_text(errors='replace').splitlines()
             if x.startswith('job_dir=')]
    if len(lines) > 1:
        raise RuntimeError(f'multiple job directories in {log}')
    return Path(lines[0]) if lines else None


def terminate_failed_attempt(pid, job):
    if not alive(pid, str(ROOT / 'runner.py')):
        return
    if os.getpgid(pid) != pid:
        raise RuntimeError(f'refusing to signal unexpected process group: {pid}')
    event('terminating_failed_attempt', pid=pid, job=str(job))
    os.killpg(pid, signal.SIGTERM)
    for _ in range(20):
        if not alive(pid, str(ROOT / 'runner.py')):
            return
        time.sleep(0.5)
    if alive(pid, str(ROOT / 'runner.py')) and os.getpgid(pid) == pid:
        os.killpg(pid, signal.SIGKILL)


def await_attempt(sequence, number, pid, log):
    while alive(pid, str(ROOT / 'runner.py')):
        job = job_from_log(log)
        if job and (job / 'train.log').is_file():
            with (job / 'train.log').open('rb') as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 131072))
                tail = f.read().decode(errors='replace')
            if 'Traceback (most recent call last)' in tail:
                terminate_failed_attempt(pid, job)
                break
        time.sleep(5)
    job = job_from_log(log)
    if job is None or not (job / 'status.json').is_file():
        return {'success': False, 'reason': 'runner exited without job status', 'log': str(log)}
    status = json.loads((job / 'status.json').read_text())
    error_text = status.get('error', '')
    for name in ('failure.log', 'train.log'):
        p = job / name
        if p.is_file():
            with p.open('rb') as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 131072))
                error_text += f.read().decode(errors='replace')
    oom = 'outofmemoryerror' in error_text.lower() or 'cuda out of memory' in error_text.lower()
    if status.get('state') != 'complete' or status.get('exit_code') != 0 or not status.get('benchmark'):
        return {'success': False, 'reason': status.get('error', 'incomplete or terminated attempt'),
                'out_of_memory': oom, 'job': str(job), 'log': str(log)}
    provenance = json.loads((job / 'provenance.json').read_text())['sha256']
    for path, expected in provenance.items():
        if digest(path) != expected:
            raise RuntimeError(f'job provenance changed: {path}')
    expected = len(json.loads((job / 'associations.json').read_text())['target'])
    for name in ('metrics.json', 'common-grid-512.json'):
        metric = json.loads((job / name).read_text())
        if metric['frame_count'] != expected or metric['valid_psnr_frame_count'] != expected:
            return {'success': False, 'reason': f'incomplete frame metrics: {name}',
                    'job': str(job), 'log': str(log)}
    return {'success': True, 'job': str(job), 'log': str(log), 'frames': expected,
            'warnings': status.get('warnings', [])}


def main():
    with (ROOT / 'queue.lock').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(65536, hard)), hard))
    verify_receipt('monogs')
    seal = seal_sources()
    with (ROOT / 'source-seal.json').open('x') as f:
        json.dump(seal, f, indent=2)
    first = json.loads((ROOT / 'first-attempt.json').read_text())
    event('queue_started', scenes=len(SCENES), max_attempts=MAX_ATTEMPTS,
          adopted_pid=first['pid'], source_count=len(seal))
    for sequence in SCENES:
        exclusive = False

        def run_one(number):
            nonlocal exclusive
            verify_receipt('monogs')
            check_seal(seal)
            if sequence == first['sequence'] and number == 1:
                pid, log = int(first['pid']), Path(first['log'])
                event('adopted', sequence=sequence, attempt=number, pid=pid, log=str(log))
            else:
                state('waiting_for_gpu', sequence=sequence, attempt=number, exclusive=exclusive)
                while not gpu_ready(exclusive):
                    time.sleep(30)
                check_seal(seal)
                log = ROOT / f'{sequence}-attempt{number}.log'
                cmd = [str(BASE / 'monogs/env/bin/python'), '-u', str(ROOT / 'runner.py'),
                       sequence, '3', str(ROOT / 'runs')]
                with log.open('x') as stream:
                    process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                pid = process.pid
                event('started', sequence=sequence, attempt=number, pid=pid, gpu=3, log=str(log))
            state('running', sequence=sequence, attempt=number, pid=pid, gpu=3, log=str(log))
            result = await_attempt(sequence, number, pid, log)
            check_seal(seal)
            event('attempt_finished', sequence=sequence, attempt=number, **result)
            if not result['success'] and result.get('out_of_memory'):
                exclusive = True
            return result

        result, attempts = run_attempts(run_one, max_attempts=MAX_ATTEMPTS)
        record = {'sequence': sequence, 'attempts': attempts, **result}
        (completed if result['success'] else failed).append(record)
        state('running')
    state('complete_with_failures' if failed else 'complete')
    event('queue_finished', completed=len(completed), failed=len(failed))


completed = []
failed = []
if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        state('stopped', error=repr(exc), active_processes_not_terminated=True)
        event('queue_stopped', error=repr(exc), active_processes_not_terminated=True)
        raise
