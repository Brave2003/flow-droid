#!/usr/bin/env python3
"""Resume validated dynamic TUM jobs without repeating completed sequences."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path.home() / 'code/baselines-reval'
ORIGINAL = BASE / 'flow4dgs/recovery-raft-20261109/tum_queue_recovery.py'
OLD_QUEUE = ORIGINAL.parent / 'tum-queue'
QUEUE = ORIGINAL.parent / 'tum-queue-resume-20261110'
ORDER = ('walking_xyz', 'walking_static', 'walking_rpy', 'sitting_static', 'sitting_xyz', 'sitting_rpy')
METHODS = ('flow4dgs', '4dgs')
GPU3_UUID = 'GPU-8fc4dc2d-d65b-45b7-7119-b75babd79920'


def pending_plan(completed):
    return [(method, sequence) for method in METHODS for sequence in ORDER
            if (method, sequence) not in completed]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def state(status, **fields):
    tmp = QUEUE / 'state.json.tmp'
    tmp.write_text(json.dumps({'status': status, 'completed': completed, 'failed': failed, **fields}, indent=2) + '\n')
    os.replace(tmp, QUEUE / 'state.json')


def wait_for_gpu():
    while True:
        gpu = subprocess.check_output(['nvidia-smi', '-i', '3', '--query-gpu=uuid,memory.free',
                                       '--format=csv,noheader,nounits'], text=True).strip().split(',')
        uuid, free = (x.strip() for x in gpu)
        if uuid != GPU3_UUID:
            raise RuntimeError('GPU 3 UUID changed')
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader,nounits'], text=True).splitlines()
        pids = [row.split(',')[1].strip() for row in apps if row.split(',')[0].strip() == uuid]
        if not pids and int(free) >= 20000:
            return
        print('WAIT_GPU3', 'free_mib', free, 'compute_pids', pids, flush=True)
        time.sleep(30)


def validated_previous(runner):
    found = {}
    for method in METHODS:
        root = BASE / method / 'runs'
        for path in sorted(root.glob('freiburg3_*/complete.json')):
            job = path.parent
            invocation = json.loads((job / 'invocation.json').read_text())
            name = invocation.get('sequence', '')
            if invocation.get('method') != method or not name.startswith('freiburg3_'):
                continue
            sequence = name.removeprefix('freiburg3_')
            if sequence not in ORDER:
                continue
            expected = runner.AUDIT[name]['rgb_depth_pose_times']
            info = json.loads(path.read_text())
            if info.get('frame_count') != len(expected):
                continue
            source_path = Path(invocation['source_seal'])
            if json.loads(source_path.read_text()) != runner.SEALS[method]:
                continue
            manifest = json.loads((Path(info['export']) / 'manifest.json').read_text())
            observed = [[str(x['rgb_timestamp']), str(x['depth_timestamp']), str(x['pose_timestamp'])]
                        for x in manifest['frames']]
            if observed != expected or len(observed) != manifest['frame_count']:
                raise RuntimeError(f'completed job frame association mismatch: {job}')
            for n in ('unified-metrics.json', 'common-grid-512.json'):
                metric = json.loads((job / n).read_text())
                if metric['frame_count'] != len(expected):
                    raise RuntimeError(f'incomplete completed-job metrics: {job / n}')
            key = (method, sequence)
            if key in found:
                raise RuntimeError(f'multiple completed jobs need manual review: {key}')
            found[key] = str(job)
    return found


def main():
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / 'queue.lock').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    with (QUEUE / 'continuation-provenance.json').open('x') as f:
        json.dump({'supervisor_sha256': digest(__file__), 'original_queue_sha256': digest(ORIGINAL),
                   'original_queue': str(OLD_QUEUE)}, f, indent=2)
    spec = importlib.util.spec_from_file_location('prior_dynamic_queue', ORIGINAL)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.QUEUE = QUEUE
    runner.gpu_guard = wait_for_gpu
    runner.SEALS['evaluator'] = runner.evaluator_seal()
    if runner.SEALS['evaluator'] != json.loads((OLD_QUEUE / 'source-evaluator.json').read_text()):
        raise RuntimeError('shared evaluator changed since original queue')
    for method in METHODS:
        runner.SEALS[method] = runner.source_seal(runner.code_root(method))
        if runner.SEALS[method] != json.loads((OLD_QUEUE / ('source-' + method + '.json')).read_text()):
            raise RuntimeError(f'{method} source changed since original queue')
    for name, seal in runner.SEALS.items():
        with (QUEUE / ('source-' + name + '.json')).open('x') as f:
            json.dump(seal, f, indent=2)
    previous = validated_previous(runner)
    completed.extend({'method': m, 'sequence': s, 'job': job, 'source': 'previous'}
                     for (m, s), job in previous.items())
    print('IMPORTED', json.dumps(completed), flush=True)
    plan = pending_plan(set(previous))
    for method, sequence in plan:
        for attempt in range(1, 4):
            already = validated_previous(runner)
            if (method, sequence) in already:
                completed.append({'method': method, 'sequence': sequence,
                                  'job': already[(method, sequence)], 'source': 'recovered'})
                state('running')
                break
            state('running', method=method, sequence=sequence, attempt=attempt)
            print('ATTEMPT', method, sequence, attempt, flush=True)
            try:
                runner.launch(method, sequence)
                found = validated_previous(runner)
                job = found[(method, sequence)]
                completed.append({'method': method, 'sequence': sequence, 'job': job, 'attempts': attempt})
                state('running')
                break
            except Exception as exc:
                print('ATTEMPT_FAILED', method, sequence, attempt, repr(exc), flush=True)
                if attempt == 3:
                    failed.append({'method': method, 'sequence': sequence, 'error': repr(exc), 'attempts': attempt})
                    state('running')
    if failed:
        state('complete_with_failures')
        print('QUEUE_INCOMPLETE', json.dumps(failed), flush=True)
        return
    if len(validated_previous(runner)) != len(METHODS) * len(ORDER):
        raise RuntimeError('not all dynamic TUM sequences have verified results')
    with (OLD_QUEUE / 'queue.log').open('a') as f:
        f.write('\nHANDOFF_COMPLETE ' + str(QUEUE) + '\nQUEUE_COMPLETE\n')
    state('complete')
    print('QUEUE_COMPLETE', flush=True)


completed = []
failed = []
if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        QUEUE.mkdir(parents=True, exist_ok=True)
        state('stopped', error=repr(exc), active_processes_not_terminated=True)
        raise
