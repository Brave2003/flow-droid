#!/usr/bin/env python3
"""Run the two remaining sitting sequences without interrupting GPU 3 training."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path.home() / 'code/baselines-reval'
OLD = BASE / 'flow4dgs/recovery-raft-20261109/tum-queue-resume-20261110'
ROOT = BASE / 'flow4dgs/recovery-raft-20261109/tum-gpu01-sitting'
TARGETS = ((0, 'sitting_rpy'), (1, 'sitting_xyz'))


def reservation_safe(sequence, completed, current):
    return sequence not in completed and sequence != current


def should_hold_supervisor(method, sequence, outstanding):
    return bool(outstanding and method == '4dgs' and sequence in
                ('walking_rpy', 'sitting_static', 'sitting_xyz', 'sitting_rpy'))


def validate_adoption(jobs):
    gpus = [item['gpu'] for item in jobs]
    sequences = [item['sequence'] for item in jobs]
    pids = [item['worker_pid'] for item in jobs]
    if len(set(gpus)) != len(jobs) or len(set(sequences)) != len(jobs) or len(set(pids)) != len(jobs):
        raise ValueError('duplicate GPU, sequence or worker in reservation')


def worker(gpu, sequence):
    os.environ['TUM_PARALLEL_GPU'] = str(gpu)
    spec = importlib.util.spec_from_file_location('gpu01_runner', ROOT / 'tum_queue_gpu01.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.QUEUE = OLD
    runner.SEALS['4dgs'] = json.loads((OLD / 'source-4dgs.json').read_text())
    runner.SEALS['evaluator'] = json.loads((OLD / 'source-evaluator.json').read_text())
    state = json.loads((OLD / 'state.json').read_text())
    completed = set()
    for path in (BASE / '4dgs/runs').glob('freiburg3_*/complete.json'):
        invocation = json.loads((path.parent / 'invocation.json').read_text())
        if invocation.get('method') == '4dgs':
            completed.add(invocation.get('sequence', '').removeprefix('freiburg3_'))
    current = state.get('sequence') if state.get('method') == '4dgs' else None
    if not reservation_safe(sequence, completed, current):
        raise RuntimeError(f'sequence already completed or running: {sequence}')
    for invocation_path in (BASE / '4dgs/runs').glob('freiburg3_*/invocation.json'):
        invocation = json.loads(invocation_path.read_text())
        if invocation.get('method') != '4dgs' or invocation.get('sequence') != 'freiburg3_' + sequence:
            continue
        pid_path = invocation_path.parent / 'train.pid'
        if pid_path.is_file() and (Path('/proc') / pid_path.read_text().strip()).exists():
            raise RuntimeError(f'sequence already has a live process: {sequence}')
    runner.launch('4dgs', sequence)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'reservation.lock').open('x').close()
    initial = json.loads((OLD / 'state.json').read_text())
    if initial.get('status') != 'running' or (initial.get('method'), initial.get('sequence')) != ('4dgs', 'walking_xyz'):
        raise RuntimeError('GPU 3 queue moved; refuse unsafe reservation')
    supervisor = int((OLD / 'queue.lock').read_text().strip())
    cmd = (Path('/proc') / str(supervisor) / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    if 'resume_dynamic_tum.py' not in cmd:
        raise RuntimeError('GPU 3 supervisor identity changed')
    state = {'status': 'running', 'gpu3_supervisor': supervisor, 'jobs': [], 'supervisor_paused': False}
    state_path = ROOT / 'reservation.json'
    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        os.replace(tmp, state_path)
    processes = []
    paused = False
    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for gpu, sequence in TARGETS:
            log = (ROOT / (sequence + '.log')).open('x')
            proc = subprocess.Popen([sys.executable, '-u', __file__, 'worker', str(gpu), sequence],
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((proc, log))
            state['jobs'].append({'gpu': gpu, 'sequence': sequence, 'worker_pid': proc.pid})
        save()
        print('STARTED', state['jobs'], flush=True)
        while any(proc.poll() is None for proc, _ in processes):
            original = json.loads((OLD / 'state.json').read_text())
            if not paused and should_hold_supervisor(original.get('method'), original.get('sequence'), True):
                os.kill(supervisor, signal.SIGSTOP)
                paused = True
                state['supervisor_paused'] = True
                save()
                print('HELD_SUPERVISOR', supervisor, 'current GPU 3 training continues', flush=True)
            time.sleep(3)
        for item, (proc, log) in zip(state['jobs'], processes):
            item['exit_code'] = proc.wait()
            log.close()
        state['status'] = 'complete' if all(x['exit_code'] == 0 for x in state['jobs']) else 'complete_with_failures'
        save()
        print('FINISHED', state['jobs'], flush=True)
    finally:
        if paused:
            os.kill(supervisor, signal.SIGCONT)
            state['supervisor_paused'] = False
            save()
            print('RESUMED_SUPERVISOR', supervisor, flush=True)


def process_alive(pid):
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def worker_alive(job):
    pid = job['worker_pid']
    if not process_alive(pid):
        return False
    args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    expected = [b'worker', str(job['gpu']).encode(), job['sequence'].encode()]
    if args[-4:-1] != expected:
        raise RuntimeError(f'worker PID {pid} no longer belongs to {job["sequence"]}')
    return True


def resume(old_controller):
    state_path = ROOT / 'reservation.json'
    state = json.loads(state_path.read_text())
    extra = json.loads((ROOT / 'reservation-gpu2.json').read_text())
    job = {key: extra[key] for key in ('gpu', 'sequence', 'worker_pid')}
    state['jobs'].append(job)
    validate_adoption(state['jobs'])
    supervisor = state['gpu3_supervisor']
    if state['status'] != 'running' or state['supervisor_paused']:
        raise RuntimeError('existing reservation is not available for handoff')
    if not all(worker_alive(item) for item in state['jobs']):
        raise RuntimeError('worker changed before reservation handoff')
    command = (Path('/proc') / str(old_controller) / 'cmdline').read_bytes()
    if b'parallel_tum_gpu01.py' not in command or b'\0worker\0' in command:
        raise RuntimeError('old coordinator identity changed')
    supervisor_command = (Path('/proc') / str(supervisor) / 'cmdline').read_bytes()
    if b'resume_dynamic_tum.py' not in supervisor_command:
        raise RuntimeError('GPU 3 supervisor identity changed')

    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        os.replace(tmp, state_path)

    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    old_frozen = False
    paused = False
    try:
        os.kill(old_controller, signal.SIGSTOP)
        old_frozen = True
        previous = json.loads(state_path.read_text())
        if previous['status'] != 'running' or previous['supervisor_paused']:
            raise RuntimeError('existing reservation changed during handoff')
        if previous['jobs'] != state['jobs'][:-1]:
            raise RuntimeError('existing workers changed during handoff')
        os.kill(supervisor, signal.SIGSTOP)
        paused = True
        os.kill(old_controller, signal.SIGTERM)
        os.kill(old_controller, signal.SIGCONT)
        old_frozen = False
        for _ in range(50):
            if not process_alive(old_controller):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError('old coordinator did not exit')
        state['coordinator_pid'] = os.getpid()
        state['handoff_from'] = old_controller
        state['supervisor_paused'] = True
        for item in state['jobs']:
            item['status'] = 'running'
        save()
        print('ADOPTED', state['jobs'], flush=True)
        while True:
            active = []
            for item in state['jobs']:
                if item['status'] != 'running':
                    continue
                if worker_alive(item):
                    active.append(item)
                    continue
                log = (ROOT / (item['sequence'] + '.log')).read_text(errors='replace')
                item['status'] = 'complete' if '\nCOMPLETE ' in '\n' + log else 'failed_or_unvalidated'
                save()
                print('WORKER_FINISHED', item, flush=True)
            original = json.loads((OLD / 'state.json').read_text())
            hold = should_hold_supervisor(original.get('method'), original.get('sequence'), bool(active))
            if hold and not paused:
                os.kill(supervisor, signal.SIGSTOP)
                paused = True
                state['supervisor_paused'] = True
                save()
                print('HELD_SUPERVISOR', supervisor, flush=True)
            elif paused and not hold:
                os.kill(supervisor, signal.SIGCONT)
                paused = False
                state['supervisor_paused'] = False
                save()
                print('RESUMED_SUPERVISOR', supervisor, flush=True)
            if not active:
                state['status'] = ('complete' if all(x['status'] == 'complete' for x in state['jobs'])
                                   else 'complete_with_failures')
                save()
                print('FINISHED', state['jobs'], flush=True)
                return
            time.sleep(3)
    finally:
        if old_frozen:
            os.kill(old_controller, signal.SIGCONT)
        if paused:
            os.kill(supervisor, signal.SIGCONT)
            state['supervisor_paused'] = False
            save()
            print('RESUMED_SUPERVISOR', supervisor, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'worker':
        worker(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == 'resume':
        resume(int(sys.argv[2]))
    else:
        main()
