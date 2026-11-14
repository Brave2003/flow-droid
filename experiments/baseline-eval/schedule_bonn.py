#!/usr/bin/env python3
"""Schedule each BONN benchmark once, with validated per-method smokes.

Existing TUM work is never terminated. A light BONN run may share a known
TUM job only with verified ownership and substantial free VRAM; dynamic
methods occupy a GPU alone.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

BASE = Path('/home/brave/code/baselines-reval')
RUNS = Path('/home/brave/code/Flow-Droid-live-runs/brave')
METHODS = ('monogs', 'splatam', 'flow4dgs', '4dgs')
LIGHT = frozenset(('monogs', 'splatam'))
SCENES = ('balloon', 'balloon2', 'person_tracking', 'person_tracking2',
          'placing_nonobstructing_box', 'placing_nonobstructing_box2',
          'placing_nonobstructing_box3', 'synchronous', 'synchronous2')
TUM_SCENES = ('sitting_static', 'sitting_xyz', 'sitting_rpy',
              'walking_static', 'walking_xyz', 'walking_rpy')
GPU_UUIDS = {
    0: 'GPU-584df79c-21f4-3a25-a711-91c380416c58',
    1: 'GPU-37f32165-c138-0f21-96df-e3848dc0b077',
    2: 'GPU-82581868-5a66-238d-cc36-bfcb3be11214',
    3: 'GPU-8fc4dc2d-d65b-45b7-7119-b75babd79920',
}


def can_place(method, active_methods, free_mib, *, foreign, tum_complete):
    if foreign or free_mib < 20000 or len(active_methods) >= 2:
        return False
    if active_methods == ['tum']:
        return method in LIGHT and free_mib >= 24000
    if not tum_complete:
        return False
    if not active_methods:
        return True
    return method in LIGHT and all(m in LIGHT for m in active_methods)


def candidate_gpus(snapshot, excluded):
    return [gpu for gpu in sorted(snapshot) if gpu not in excluded]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def alive(pid, expected):
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        return stat[0] != 'Z' and expected in cmd
    except FileNotFoundError:
        return False


def tum_complete(gpu):
    if gpu in (0, 1):
        folder = ('monogs/queues/tum6-continue-quarantine-20261109' if gpu == 0
                  else 'splatam/queues/tum6-98aea426')
        path = BASE / folder / 'queue_state.json'
        return path.is_file() and json.loads(path.read_text()).get('status') in ('complete', 'complete_with_quarantined')
    if gpu == 2:
        root = RUNS / 'mask-source-u-only-20261109/scientific'
        for name in TUM_SCENES:
            path = root / ('freiburg3_' + name) / 'status.json'
            if not path.is_file() or json.loads(path.read_text()).get('state') != 'complete':
                return False
        return not alive(3918632, 'queue_u_only.py')
    path = BASE / 'flow4dgs/recovery-raft-20261109/tum-queue/queue.log'
    return path.is_file() and 'QUEUE_COMPLETE' in path.read_text(errors='replace').splitlines()

def tum_launcher(gpu):
    if gpu not in (0, 1):
        return None
    folder = ('monogs/queues/tum6-continue-quarantine-20261109' if gpu == 0
              else 'splatam/queues/tum6-98aea426')
    try:
        state = json.loads((BASE / folder / 'queue_state.json').read_text())
        pid = int(state['launcher_pid'])
        expected = str(Path(state['job']) / 'launch.sh')
        return pid if state['status'] == 'running' and alive(pid, expected) else None
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return None


def gpus():
    gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
    apps_text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                         '--format=csv,noheader,nounits'], text=True)
    found = {}
    for row in gpu_text.splitlines():
        index, uuid, free = [v.strip() for v in row.split(',')]
        found[int(index)] = {'uuid': uuid, 'free_mib': int(free), 'pids': []}
    by_uuid = {x['uuid']: x for x in found.values()}
    for row in apps_text.splitlines():
        values = [v.strip() for v in row.split(',')]
        if len(values) == 2 and values[0] in by_uuid:
            by_uuid[values[0]]['pids'].append(int(values[1]))
    if {i: data['uuid'] for i, data in found.items()} != GPU_UUIDS:
        raise RuntimeError('GPU index/UUID mapping changed')
    return found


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


def verify_receipt(method):
    path = BASE / 'bonn-candidates' / method / 'alignment-validation-20261109.json'
    receipt = json.loads(path.read_text())
    if receipt['method'] != method or receipt['frame_count'] != 4805:
        raise ValueError(f'invalid alignment receipt: {path}')
    for group in ('source_and_input_list_sha256', 'logs'):
        for name, expected in receipt[group].items():
            if digest(name) != expected:
                raise ValueError(f'alignment receipt no longer matches {name}')


def critical_sources():
    files = [BASE / 'evaluator' / name for name in ('evaluate.py', 'metrics.py', 'common_grid.py')]
    files.append(Path(__file__).resolve())
    for method in METHODS:
        root = BASE / 'bonn-candidates' / method
        files += [root / 'runner.py', root / 'alignment-validation-20261109.json',
                  root / 'post-audit-adapter-20261109-verified.patch', root / 'env-freeze-20261109.txt']
        if method == 'monogs':
            files.append(root / 'degenerate-ate-20261109.patch')
        if method == 'flow4dgs':
            files.append(root / 'raft-sharing-20261109.patch')
        if method == '4dgs':
            files += [root / 'runner-ignore-ipc.py', root / 'warning-policy-20261110.patch']
        files += [p for p in (root / 'code').rglob('*') if p.is_file() and not p.is_symlink()
                  and '.git' not in p.parts and '__pycache__' not in p.parts
                  and p.suffix in ('.py', '.yaml', '.yml')]
        config = root / 'configs'
        if config.is_dir():
            files += [p for p in config.rglob('*') if p.is_file() and p.suffix in ('.py', '.yaml', '.yml')]
    return {str(path): digest(path) for path in sorted(set(files))}


def check_sources(seal):
    for path, expected in seal.items():
        if digest(path) != expected:
            raise ValueError(f'source changed since queue started: {path}')


def command(method, sequence, gpu, out, smoke):
    python = BASE / method / 'env/bin/python'
    runner = BASE / 'bonn-candidates' / method / ('runner-ignore-ipc.py' if method == '4dgs' else 'runner.py')
    if method in LIGHT:
        result = [str(python), str(runner), sequence, str(gpu), str(out)]
    else:
        result = [str(python), str(runner), '--sequence', sequence, '--gpu', str(gpu), '--output-root', str(out)]
    if smoke:
        result.append('--smoke')
    return result


def verify_smoke(path, method):
    path = Path(path)
    status = json.loads((path / 'status.json').read_text())
    if status.get('method') != method or status.get('state') != 'complete' or not status.get('smoke'):
        raise ValueError(f'invalid completed smoke: {path}')
    for name in ('metrics.json', 'common-grid-512.json'):
        metrics = json.loads((path / name).read_text())
        if metrics['frame_count'] != 11 or metrics['valid_psnr_frame_count'] != 11:
            raise ValueError(f'incomplete smoke metrics: {path / name}')
    hashes = json.loads((path / 'provenance.json').read_text())['sha256']
    for source, expected in hashes.items():
        if digest(source) != expected:
            raise ValueError(f'smoke provenance changed: {source}')


def verify_warning_smoke(path, method, receipt):
    path, receipt = Path(path).resolve(), Path(receipt).resolve()
    if not receipt.is_relative_to(path):
        raise ValueError('smoke acceptance must be inside the source job')
    data = json.loads(receipt.read_text())
    if (data.get('state'), data.get('benchmark'), data.get('method'), data.get('sequence'),
        data.get('frame_count'), data.get('source_job')) != (
        'validated_with_cuda_ipc_warning', False, method, 'synchronous', 11, str(path)
    ):
        raise ValueError(f'invalid warning smoke acceptance: {receipt}')
    hashes = data.get('source_sha256', {})
    if not hashes:
        raise ValueError(f'missing smoke evidence: {receipt}')
    for source, expected in hashes.items():
        source = Path(source).resolve()
        if not source.is_relative_to(path) or digest(source) != expected:
            raise ValueError(f'warning smoke evidence changed: {source}')


def verify_completed_benchmark(path, method, sequence):
    path = Path(path)
    status = json.loads((path / 'status.json').read_text())
    if (status.get('method'), status.get('sequence'), status.get('state'), status.get('benchmark')) != (
        method, sequence, 'complete', True
    ):
        raise ValueError(f'invalid completed benchmark: {path}')
    if method in LIGHT:
        if status.get('exit_code') != 0:
            raise ValueError(f'nonzero completed benchmark exit: {path}')
        count = len(json.loads((path / 'associations.json').read_text())['target'])
        hashes = json.loads((path / 'provenance.json').read_text())['sha256']
        metric_files = ('metrics.json', 'common-grid-512.json')
    else:
        invocation = json.loads((path / 'invocation.json').read_text())
        count = len(invocation['expected_triples'])
        hashes = invocation['candidate_and_evaluator_sha256']
        metric_files = ('native-metrics.json', 'common-grid-metrics.json')
    if count < 1:
        raise ValueError(f'empty benchmark: {path}')
    for name in metric_files:
        metrics = json.loads((path / name).read_text())
        if metrics['frame_count'] != count or metrics['valid_psnr_frame_count'] != count:
            raise ValueError(f'incomplete benchmark metrics: {path / name}')
    for source, expected in hashes.items():
        if digest(source) != expected:
            raise ValueError(f'benchmark provenance changed: {source}')


class ExistingProcess:
    def __init__(self, pid, method, job):
        self.pid = pid
        self.method = method
        self.expected = f'bonn-candidates/{method}/runner'
        self.job = Path(job)

    def poll(self):
        if alive(self.pid, self.expected):
            return None
        try:
            status = json.loads((self.job / 'status.json').read_text())
            complete = status.get('state') == 'complete'
            exit_ok = self.method not in LIGHT or status.get('exit_code') == 0
            return 0 if complete and exit_ok else 1
        except (FileNotFoundError, json.JSONDecodeError):
            return 1

    def wait(self):
        result = self.poll()
        if result is None:
            raise RuntimeError(f'adopted process {self.pid} has not exited')
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state-dir', required=True, type=Path)
    p.add_argument('--resume-manifest', type=Path)
    p.add_argument('--exclude-gpu', type=int, action='append', default=[])
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.dry_run:
        print(json.dumps({'gpus': gpus(), 'tum_complete': {str(i): tum_complete(i) for i in range(4)}}, indent=2))
        return
    root = args.state_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = os.open(root / 'scheduler.lock', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(lock, 'w') as f:
        f.write(str(os.getpid()) + '\n')
    (root / 'logs').mkdir(exist_ok=False)
    events = root / 'events.jsonl'
    active = {}
    pending = [(m, n) for n in SCENES for m in METHODS]
    done = []
    smoked = set()
    smoke_pending = list(METHODS)
    failed = {}

    def event(kind, **fields):
        with events.open('a') as f:
            f.write(json.dumps({'event': kind, 'wall_ns': time.time_ns(), **fields}) + '\n')

    def state(status, **fields):
        data = {'status': status, 'pending': len(pending), 'completed': done,
                'smokes_passed': sorted(smoked), 'smokes_pending': smoke_pending,
                'failed_methods': failed,
                'active': [{k: v[k] for k in ('pid', 'method', 'sequence', 'gpu', 'smoke')}
                           for v in active.values()], **fields}
        tmp = root / 'state.json.tmp'
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        os.replace(tmp, root / 'state.json')

    def place(method, gpu, snapshot):
        own = [v for v in active.values() if v['gpu'] == gpu]
        tum_pid = tum_launcher(gpu)
        owners = [v['pid'] for v in own] + ([tum_pid] if tum_pid is not None else [])
        foreign = any(not any(descendant(pid, owner) for owner in owners)
                      for pid in snapshot[gpu]['pids'])
        active_methods = [v['method'] for v in own] + (['tum'] if tum_pid is not None else [])
        return can_place(method, active_methods, snapshot[gpu]['free_mib'],
                         foreign=foreign, tum_complete=tum_complete(gpu))

    def launch(method, sequence, gpu, smoke):
        verify_receipt(method)
        check_sources(seal)
        if shutil.disk_usage(BASE).free < 50 * 1024 ** 3:
            raise RuntimeError('fewer than 50 GiB free; preserving existing experiment outputs')
        label = ('smoke' if smoke else 'run') + '-' + method + '-' + sequence
        log = root / 'logs' / (label + '.log')
        output = root / ('smoke' if smoke else 'runs') / method
        cmd = command(method, sequence, gpu, output, smoke)
        stream = log.open('x')
        try:
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            stream.close()
            raise
        entry = {'process': process, 'stream': stream, 'pid': process.pid, 'method': method,
                 'sequence': sequence, 'gpu': gpu, 'smoke': smoke, 'log': str(log)}
        active[process.pid] = entry
        event('started', **{k: entry[k] for k in ('pid', 'method', 'sequence', 'gpu', 'smoke', 'log')})
        return entry

    def reap(entry):
        rc = entry['process'].wait()
        if entry['stream'] is not None:
            entry['stream'].close()
        del active[entry['pid']]
        text = Path(entry['log']).read_text(errors='replace')
        paths = [line.split('=', 1)[1] if line.startswith('job_dir=') else line[4:]
                 for line in text.splitlines() if line.startswith('job_dir=') or line.startswith('JOB ')]
        if len(paths) != 1:
            raise RuntimeError(f"runner did not report one job directory: {entry['log']}")
        path = Path(paths[0])
        result = json.loads((path / 'status.json').read_text())
        if rc != 0 or result.get('state') != 'complete' or result.get('benchmark') != (not entry['smoke']):
            raise RuntimeError(f"{entry['method']} {entry['sequence']} failed; see {path}")
        event('completed', method=entry['method'], sequence=entry['sequence'], gpu=entry['gpu'],
              smoke=entry['smoke'], job=str(path))
        if entry['smoke']:
            smoked.add(entry['method'])
        else:
            done.append({'method': entry['method'], 'sequence': entry['sequence'], 'job': str(path)})

    try:
        for method in METHODS:
            verify_receipt(method)
        seal = critical_sources()
        (root / 'source-seal.json').write_text(json.dumps(seal, indent=2) + '\n')
        event('source_sealed', files=len(seal))
        if args.resume_manifest:
            resume = json.loads(args.resume_manifest.read_text())
            for method, job in resume.get('completed_smokes', {}).items():
                if method not in smoke_pending:
                    raise ValueError(f'duplicate or unknown smoke: {method}')
                verify_smoke(job, method)
                smoke_pending.remove(method)
                smoked.add(method)
                event('imported_smoke', method=method, job=job)
            for method, item in resume.get('warning_smokes', {}).items():
                if method not in smoke_pending:
                    raise ValueError(f'duplicate or unknown warning smoke: {method}')
                verify_warning_smoke(item['job'], method, item['receipt'])
                smoke_pending.remove(method)
                smoked.add(method)
                event('imported_warning_smoke', method=method, job=item['job'],
                      receipt=item['receipt'], receipt_sha256=digest(item['receipt']))
            for item in resume.get('completed', []):
                method, sequence = item['method'], item['sequence']
                job = Path(item['job']).resolve()
                if not job.is_relative_to(BASE):
                    raise ValueError('completed benchmark must be inside the benchmark root')
                verify_completed_benchmark(job, method, sequence)
                pending.remove((method, sequence))
                done.append({'method': method, 'sequence': sequence, 'job': str(job)})
                event('imported_completed', method=method, sequence=sequence, job=str(job))
            failed.update(resume.get('failed_methods', {}))
            for method in failed:
                if method in smoke_pending:
                    smoke_pending.remove(method)
            for item in resume.get('active', []):
                method, sequence = item['method'], item['sequence']
                job = Path(item['job']).resolve()
                log = Path(item['log']).resolve()
                if not job.is_relative_to(BASE) or not log.is_relative_to(BASE):
                    raise ValueError('adopted job and log must be inside the benchmark root')
                status = json.loads((job / 'status.json').read_text())
                smoke = bool(item.get('smoke', False))
                if (status.get('method'), status.get('sequence'), status.get('benchmark')) != (
                    method, sequence, not smoke
                ):
                    raise ValueError(f'adopted job metadata mismatch: {job}')
                if method in LIGHT:
                    if status.get('gpu_index') != item['gpu'] or status.get('smoke') != smoke:
                        raise ValueError(f'adopted light job GPU mismatch: {job}')
                else:
                    invocation = json.loads((job / 'invocation.json').read_text())
                    if invocation.get('cuda_visible_devices') != str(item['gpu']):
                        raise ValueError(f'adopted dynamic job GPU mismatch: {job}')
                if smoke:
                    smoke_pending.remove(method)
                else:
                    pending.remove((method, sequence))
                pid = int(item['pid'])
                entry = {'process': ExistingProcess(pid, method, job), 'stream': None, 'pid': pid,
                         'method': method, 'sequence': sequence, 'gpu': item['gpu'],
                         'smoke': smoke, 'log': str(log)}
                active[pid] = entry
                event('adopted', pid=pid, method=method, sequence=sequence, gpu=item['gpu'], job=str(job))
        while pending or smoke_pending or active:
            for entry in list(active.values()):
                if entry['process'].poll() is not None:
                    try:
                        check_sources(seal)
                        reap(entry)
                    except Exception as exc:
                        active.pop(entry['pid'], None)
                        if entry['stream'] is not None:
                            entry['stream'].close()
                        failed[entry['method']] = str(exc)
                        event('failed', method=entry['method'], error=str(exc))
            runnable = [pair for pair in pending if pair[0] not in failed]
            remaining_smokes = [method for method in smoke_pending if method not in failed]
            if not active and not runnable and not remaining_smokes:
                state('blocked' if failed else 'complete')
                event('queue_blocked' if failed else 'queue_complete', jobs=len(done))
                return
            snapshot = gpus()
            for gpu in candidate_gpus(snapshot, set(args.exclude_gpu)):
                launched = False
                for method in list(smoke_pending):
                    if method not in failed and place(method, gpu, snapshot):
                        launch(method, 'synchronous', gpu, True)
                        smoke_pending.remove(method)
                        launched = True
                        break
                if not launched:
                    for method, sequence in list(pending):
                        if method in smoked and method not in failed and place(method, gpu, snapshot):
                            launch(method, sequence, gpu, False)
                            pending.remove((method, sequence))
                            break
            state('running')
            if pending or smoke_pending or active:
                time.sleep(30)
        state('complete')
        event('queue_complete', jobs=len(done))
    except BaseException as exc:
        state('stopped', error=repr(exc), active_processes_not_terminated=True)
        event('stopped', error=repr(exc), active_processes_not_terminated=True)
        raise


if __name__ == '__main__':
    main()
