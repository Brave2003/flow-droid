#!/usr/bin/env python3
"""Resume Flow4DGS BONN evaluations without disturbing existing jobs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/home/brave/code/baselines-reval')
PREVIOUS = BASE / 'bonn-parallel-20261109/scheduler-no-gpu0'
ROOT = BASE / 'bonn-parallel-20261109/flow4dgs-resume-20261110'
SCHEDULER = BASE / 'evaluator/schedule_bonn_no_gpu0_v2.py'
RUNNER = BASE / 'bonn-candidates/flow4dgs/runner-ignore-ipc.py'
POLICY = BASE / 'bonn-candidates/flow4dgs/warning-policy-20261110.patch'
ACCEPTANCE = PREVIOUS / 'runs/flow4dgs/flow4dgs-balloon2-benchmark-20261110-031307-f81bd74c6103/post-warning-validation-20261110/acceptance.json'
SCENES = ('balloon', 'balloon2', 'person_tracking', 'person_tracking2',
          'placing_nonobstructing_box', 'placing_nonobstructing_box2',
          'placing_nonobstructing_box3', 'synchronous', 'synchronous2')


def pending_sequences(completed):
    return [sequence for sequence in SCENES if sequence not in completed]


def can_launch(gpu, free_mib, pids, previous_active, own_gpus, previous_status, descendant, *, include_gpu0=False):
    if gpu in own_gpus or free_mib < 24000:
        return False
    if gpu == 0:
        return include_gpu0 and not pids
    if gpu not in (1, 2):
        return False
    other = [x for x in previous_active if x['gpu'] == gpu]
    if len(other) == 1 and other[0]['method'] == '4dgs' and not other[0]['smoke']:
        return all(descendant(pid, other[0]['pid']) for pid in pids)
    return not other and not pids and previous_status in ('blocked', 'complete')


def validate_resume_partition(completed, active, pending, failures):
    names = ([item['sequence'] for item in completed] + [item['sequence'] for item in active]
             + list(pending) + [item['sequence'] for item in failures])
    if len(names) != len(SCENES) or set(names) != set(SCENES):
        raise ValueError('resume state contains missing, duplicate, or unexpected sequences')


def queue_parent_state(pid, *, allow_retired):
    try:
        state = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
    except FileNotFoundError:
        state = None
    if state in ('T', 't'):
        return 'paused'
    if state in (None, 'Z') and allow_retired:
        return 'retired'
    raise ValueError('source supervisor must be paused or explicitly retired')


def matches_retired_runner(item, prior_root):
    try:
        argv = (Path('/proc') / str(item['pid']) / 'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return False
    pairs = ((b'--sequence', str(item['sequence']).encode()),
             (b'--gpu', str(item['gpu']).encode()),
             (b'--output-root', str(Path(prior_root) / 'runs').encode()))
    return (str(RUNNER).encode() in argv and
            all(any(argv[i:i + 2] == list(pair) for i in range(len(argv) - 1)) for pair in pairs))


def resolve_main_queue(previous, queue_base):
    root, seen = Path(previous).resolve(), set()
    queue_base = Path(queue_base).resolve()
    while True:
        if not root.is_relative_to(queue_base) or root in seen:
            raise ValueError('invalid or cyclic scheduler handover')
        seen.add(root)
        state = json.loads((root / 'state.json').read_text())
        if state.get('status') != 'handed_off':
            return root, state
        target = Path(state['handoff_state']).resolve()
        if target.name != 'state.json' or not target.is_relative_to(queue_base):
            raise ValueError('handover points outside benchmark queues')
        root = target.parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_warning_benchmark(receipt):
    receipt = Path(receipt).resolve()
    data = json.loads(receipt.read_text())
    job = Path(data['source_job']).resolve()
    if (not receipt.is_relative_to(job) or not job.is_relative_to(PREVIOUS)
            or (data.get('state'), data.get('benchmark'), data.get('method'), data.get('sequence')) !=
               ('validated_with_cuda_ipc_warning', True, 'flow4dgs', 'balloon2')
            or data.get('frame_count', 0) < 1 or not data.get('source_sha256')):
        raise ValueError('invalid CUDA IPC acceptance receipt')
    for name, expected in data['source_sha256'].items():
        source = Path(name).resolve()
        if not source.is_relative_to(job) or digest(source) != expected:
            raise ValueError(f'accepted evidence changed: {source}')
    return job


def write_state(status, completed, pending, active, failures, **extra):
    tmp = ROOT / 'state.json.tmp'
    tmp.write_text(json.dumps({'status': status, 'completed': completed, 'pending': pending,
                               'active': [{k: job[k] for k in ('sequence', 'gpu', 'pid', 'attempt', 'log')}
                                          for job in active.values()],
                               'failures': failures, **extra}, indent=2) + '\n')
    os.replace(tmp, ROOT / 'state.json')


def event(kind, **fields):
    with (ROOT / 'events.jsonl').open('a') as f:
        f.write(json.dumps({'event': kind, 'wall_ns': time.time_ns(), **fields}) + '\n')


def reported_job(log):
    lines = [line[4:] for line in Path(log).read_text(errors='replace').splitlines()
             if line.startswith('JOB ')]
    if len(lines) != 1:
        raise ValueError('runner must report exactly one job directory')
    path = Path(lines[0]).resolve()
    log_root = Path(log).resolve().parent.parent
    if not log_root.is_relative_to(BASE / 'bonn-parallel-20261109') or not path.is_relative_to(log_root / 'runs'):
        raise ValueError('runner job outside its queue')
    return path


def adopt_queue(old, resume_state, *, allow_retired=False):
    resume_state = Path(resume_state).resolve()
    prior_root = resume_state.parent
    if not prior_root.is_relative_to(BASE / 'bonn-parallel-20261109') or prior_root == ROOT:
        raise ValueError('invalid source queue')
    parent = int((prior_root / 'queue.lock').read_text())
    parent_state = queue_parent_state(parent, allow_retired=allow_retired)
    prior = json.loads(resume_state.read_text())
    if prior['status'] != 'running':
        raise ValueError('source queue is not running')
    validate_resume_partition(prior['completed'], prior['active'], prior['pending'], prior['failures'])
    completed, pending, failures = list(prior['completed']), list(prior['pending']), list(prior['failures'])
    for item in completed:
        path = Path(item['job']).resolve()
        if not path.is_relative_to(BASE):
            raise ValueError('completed job outside benchmark root')
        if item.get('source') == 'warning_accepted':
            if path != verify_warning_benchmark(item['receipt']):
                raise ValueError('warning acceptance does not match imported job')
        else:
            old.verify_completed_benchmark(path, 'flow4dgs', item['sequence'])
    attempts, started = {}, {}
    for line in (prior_root / 'events.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('event') == 'started':
            attempts[row['sequence']] = max(attempts.get(row['sequence'], 0), row['attempt'])
            started[int(row['pid'])] = row
    if parent_state == 'retired':
        expected_pids = {int(item['pid']) for item in prior['active']}
        for pid, item in started.items():
            if pid not in expected_pids and old.alive(pid, 'runner') and matches_retired_runner(item, prior_root):
                raise ValueError('source queue has an unrecorded running job')
    active = {}
    for item in prior['active']:
        pid = int(item['pid'])
        if pid in active:
            raise ValueError('duplicate active process')
        log = Path(item['log']).resolve()
        if not log.is_relative_to(prior_root / 'logs'):
            raise ValueError('active log outside source queue')
        job = reported_job(log)
        status = json.loads((job / 'status.json').read_text())
        invocation = json.loads((job / 'invocation.json').read_text())
        if ((status.get('method'), status.get('sequence'), status.get('benchmark'), status.get('runner_pid')) !=
                ('flow4dgs', item['sequence'], True, pid) or
                invocation.get('cuda_visible_devices') != str(item['gpu'])):
            raise ValueError('active job metadata does not match source queue')
        if parent_state == 'retired':
            recorded = started.get(pid)
            if not recorded or (recorded['sequence'], recorded['gpu']) != (item['sequence'], item['gpu']):
                raise ValueError('active job not recorded in source queue events')
            proc = Path('/proc') / str(pid) / 'stat'
            if proc.exists() and proc.read_text().rsplit(')', 1)[1].split()[0] != 'Z':
                if not matches_retired_runner(item, prior_root):
                    raise ValueError('retired queue process does not match recorded runner')
        elif old.alive(pid, 'runner') and not old.descendant(pid, parent):
            raise ValueError('active job is not a child of the paused supervisor')
        active[pid] = dict(item, process=old.ExistingProcess(pid, 'flow4dgs', job), stream=None)
    return completed, pending, active, failures, attempts


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-dir', type=Path, default=ROOT)
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--include-gpu0', action='store_true')
    parser.add_argument('--allow-retired-parent', action='store_true')
    args = parser.parse_args()
    ROOT = args.state_dir.resolve()
    if not ROOT.is_relative_to(BASE / 'bonn-parallel-20261109'):
        raise ValueError('queue directory outside benchmark root')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'queue.lock').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    (ROOT / 'logs').mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location('previous_bonn_scheduler', SCHEDULER)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    main_root, previous = resolve_main_queue(PREVIOUS, BASE / 'bonn-parallel-20261109')
    if 'flow4dgs' not in previous['failed_methods']:
        raise RuntimeError('original scheduler still owns Flow4DGS; refusing duplicate scheduling')
    if args.resume_state:
        completed, pending, active, failures, attempts = adopt_queue(
            old, args.resume_state, allow_retired=args.allow_retired_parent)
        print('ADOPTED', [(item['sequence'], item['pid']) for item in active.values()], flush=True)
    else:
        expected = next(x for x in previous['completed'] if x['method'] == 'flow4dgs' and x['sequence'] == 'balloon')
        old.verify_completed_benchmark(expected['job'], 'flow4dgs', 'balloon')
        accepted = verify_warning_benchmark(ACCEPTANCE)
        completed = [{'sequence': 'balloon', 'job': expected['job'], 'source': 'previous'},
                     {'sequence': 'balloon2', 'job': str(accepted), 'source': 'warning_accepted',
                      'receipt': str(ACCEPTANCE)}]
        pending = pending_sequences({x['sequence'] for x in completed})
        active, failures, attempts = {}, [], {}
    sources = {str(p): digest(p) for p in (Path(__file__).resolve(), RUNNER, POLICY, SCHEDULER,
               BASE / 'evaluator/evaluate.py', BASE / 'evaluator/metrics.py', BASE / 'evaluator/common_grid.py')}
    (ROOT / 'source-seal.json').write_text(json.dumps(sources, indent=2) + '\n')
    event('imported_completed', completed=completed)
    if args.resume_state:
        event('adopted', state=str(args.resume_state.resolve()), sha256=digest(args.resume_state),
              active=[{'pid': x['pid'], 'sequence': x['sequence']} for x in active.values()])
    write_state('running', completed, pending, active, failures)
    while pending or active:
        for pid, job in list(active.items()):
            code = job['process'].poll()
            if code is None:
                continue
            if job['stream'] is not None:
                job['stream'].close()
            del active[pid]
            try:
                path = reported_job(job['log'])
                if code != 0:
                    if (path / 'complete.json').exists():
                        raise ValueError(f'completed output needs manual review: {path}')
                    raise RuntimeError(f'runner exited {code}: {path}')
                old.verify_completed_benchmark(path, 'flow4dgs', job['sequence'])
                result = {'sequence': job['sequence'], 'job': str(path), 'attempts': job['attempt']}
                completed.append(result)
                event('completed', **result)
            except Exception as exc:
                error = {'sequence': job['sequence'], 'attempt': job['attempt'], 'error': repr(exc), 'log': job['log']}
                event('failed', **error)
                if job['attempt'] < 3 and 'needs manual review' not in str(exc):
                    pending.insert(0, job['sequence'])
                else:
                    failures.append(error)
        main_root, previous = resolve_main_queue(PREVIOUS, BASE / 'bonn-parallel-20261109')
        if previous['status'] == 'running' and not old.alive(int((main_root / 'scheduler.lock').read_text()), 'schedule_bonn'):
            raise RuntimeError('original scheduler exited without recording its final state')
        if args.include_gpu0 and previous['status'] == 'running':
            main_pid = int((main_root / 'scheduler.lock').read_text())
            argv = (Path('/proc') / str(main_pid) / 'cmdline').read_bytes().split(b'\0')
            if not any(argv[i:i + 2] == [b'--exclude-gpu', b'0'] for i in range(len(argv) - 1)):
                raise RuntimeError('original dispatcher does not exclude GPU 0')
        current = [x for x in previous['active'] if old.alive(x['pid'], 'runner')]
        snapshot = old.gpus()
        for gpu in ((0, 1, 2) if args.include_gpu0 else (1, 2)):
            if not pending or not can_launch(gpu, snapshot[gpu]['free_mib'], snapshot[gpu]['pids'], current,
                                              [x['gpu'] for x in active.values()], previous['status'], old.descendant,
                                              include_gpu0=args.include_gpu0):
                continue
            for name, expected_hash in sources.items():
                if digest(name) != expected_hash:
                    raise RuntimeError(f'source changed during queue: {name}')
            if shutil_disk_free(BASE) < 50 * 1024 ** 3:
                raise RuntimeError('less than 50 GiB free')
            sequence = pending.pop(0)
            attempt = attempts[sequence] = attempts.get(sequence, 0) + 1
            log = ROOT / 'logs' / (sequence + '-attempt-' + str(attempt) + '.log')
            stream = log.open('x')
            command = [str(BASE / 'flow4dgs/env/bin/python'), '-u', str(RUNNER), '--sequence', sequence,
                       '--gpu', str(gpu), '--output-root', str(ROOT / 'runs')]
            try:
                proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            except BaseException:
                stream.close()
                raise
            active[proc.pid] = {'sequence': sequence, 'gpu': gpu, 'pid': proc.pid, 'attempt': attempt,
                                'log': str(log), 'stream': stream, 'process': proc}
            event('started', sequence=sequence, gpu=gpu, pid=proc.pid, attempt=attempt, log=str(log))
            print('START', sequence, 'gpu', gpu, 'pid', proc.pid, flush=True)
        write_state('running', completed, pending, active, failures)
        if pending or active:
            time.sleep(20)
    write_state('complete_with_failures' if failures else 'complete', completed, pending, active, failures)
    event('queue_complete' if not failures else 'queue_complete_with_failures', failures=failures)


def shutil_disk_free(path):
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


if __name__ == '__main__':
    main()
