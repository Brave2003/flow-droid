#!/usr/bin/env python3
"""Run optional DROID-W Gaussian mapping, separate from tracker-only results."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

import run_droidw as tracker

ROOT = tracker.ROOT
CODE = tracker.CODE
PYTHON = tracker.PYTHON
ADAPTER = ROOT / 'mapping-adapter'
sys.path.insert(0, str(ADAPTER))
from timing_droidw import summarize_events


def require_stages(stages):
    required = ('tracking', 'incremental_mapping_including_wait', 'mapping_initialization',
                'mapping_frame_update', 'final_refinement')
    missing = [name for name in required if stages.get(name, {}).get('count', 0) < 1]
    if missing:
        raise ValueError(f'missing completed mapping timing stages: {missing}')


def save_trajectory_timing(job, metrics, stages, wall_seconds):
    partial = dict(metrics, method='DROID-W + optional Gaussian mapping',
                   psnr_valid_db=None, psnr_full_db=None,
                   psnr_reason='rendering not yet completed; inspect job status',
                   wall_seconds=wall_seconds, stages=stages,
                   timing_note='host timers can overlap; CUDA is not synchronized')
    tracker.save_json(job / 'trajectory-timing.json', partial)


def terminate_failed_process(proc):
    if proc.poll() is None:
        if os.getpgid(proc.pid) != proc.pid:
            raise RuntimeError('refusing to signal a process outside the job-owned group')
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def monitor(proc, log_path):
    position, suffix = 0, b''
    with log_path.open('rb') as f:
        while proc.poll() is None:
            f.seek(position)
            data = f.read()
            position = f.tell()
            text = suffix + data
            if b'Traceback (most recent call last):' in text:
                terminate_failed_process(proc)
                raise RuntimeError('mapping child traceback; stopped only its own process group')
            suffix = text[-80:]
            time.sleep(2)
    return proc.returncode


def run_job(args):
    entry, audit = tracker.entry_for(args.dataset, args.sequence, args.smoke)
    job = Path(args.job).resolve()
    if not job.is_relative_to((ROOT / 'mapping-jobs').resolve()):
        raise ValueError('mapping job must be under mapping-jobs')
    job.mkdir(parents=True, exist_ok=False)
    config_path = job / 'config.yaml'
    config_path.write_text('inherit_from: ' + json.dumps(entry['config']) +
                           '\nmapping:\n  enable: true\n  online_plotting: false\ndata:\n  output: ' +
                           json.dumps(str(job / 'output')) + '\n')
    source = json.loads((ADAPTER / 'provenance.json').read_text())
    for name, key in (('run.py', 'adapted_entry_sha256'), ('timing_droidw.py', 'stage_instrumentation_sha256'),
                      ('entrypoint.patch', 'entrypoint_patch_sha256')):
        if tracker.digest(ADAPTER / name) != source[key]:
            raise ValueError(f'mapping instrumentation changed: {name}')
    status = {'state': 'starting', 'method': 'DROID-W + optional Gaussian mapping',
              'dataset': args.dataset, 'sequence': args.sequence, 'gpu': args.gpu,
              'benchmark': not args.smoke, 'smoke': args.smoke, 'job': str(job),
              'base_config': entry['config'], 'base_config_sha256': entry['config_sha256'],
              'config_sha256': tracker.digest(config_path), 'input_audit_sha256': tracker.digest(tracker.AUDIT),
              'environment_sha256': tracker.digest(ROOT / 'env-freeze.txt'),
              'adapter_provenance_sha256': tracker.digest(ADAPTER / 'provenance.json'),
              'render_evaluator_sha256': tracker.digest(ROOT / 'render_droidw.py'),
              'entrypoint': str(ADAPTER / 'run.py'), 'seed': 43}
    tracker.save_json(job / 'status.json', status)
    try:
        env = os.environ.copy()
        env.update({'CUDA_VISIBLE_DEVICES': str(args.gpu), 'OMP_NUM_THREADS': '2',
                    'OPENBLAS_NUM_THREADS': '1', 'MPLBACKEND': 'Agg',
                    'DROIDW_STAGE_LOG': str(job / 'phase-events.jsonl'),
                    'HTTP_PROXY': 'http://127.0.0.1:7890', 'HTTPS_PROXY': 'http://127.0.0.1:7890',
                    'ALL_PROXY': 'http://127.0.0.1:7890'})
        env['LD_LIBRARY_PATH'] = (str(ROOT / 'env/targets/x86_64-linux/lib') + ':' +
                                  str(ROOT / 'env/lib') + ':' + env.get('LD_LIBRARY_PATH', ''))
        cmd = [str(PYTHON), '-u', str(ADAPTER / 'run.py'), '--config', str(config_path)]
        start = time.monotonic()
        status.update(start_wall_ns=time.time_ns(), command=cmd)
        with (job / 'train.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            status.update(state='running', train_pid=proc.pid)
            tracker.save_json(job / 'status.json', status)
            rc = monitor(proc, job / 'train.log')
        status.update(exit_code=rc, wall_seconds=time.monotonic() - start, end_wall_ns=time.time_ns())
        if rc:
            raise RuntimeError(f'upstream mapping exited {rc}; see train.log')
        status['runtime_warnings'] = tracker.check_tracker_log(job / 'train.log')
        events = [json.loads(line) for line in (job / 'phase-events.jsonl').read_text().splitlines() if line]
        stages = summarize_events(events)
        require_stages(stages)
        metrics = tracker.evaluate(entry, audit, job, args.smoke)
        save_trajectory_timing(job, metrics, stages, status['wall_seconds'])
        output = job / 'render-metrics.json'
        command = [str(PYTHON), '-u', str(ROOT / 'render_droidw.py'), '--job', str(job),
                   '--dataset', args.dataset, '--sequence', args.sequence, '--output', str(output)]
        with (job / 'render.log').open('w') as log:
            render = subprocess.run(command, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        if render.returncode:
            raise RuntimeError(f'full-frame rendering exited {render.returncode}; see render.log')
        rendered = json.loads(output.read_text())
        if rendered['frame_count'] != metrics['frame_count']:
            raise ValueError('render and trajectory do not cover the same frames')
        metrics.update(method='DROID-W + optional Gaussian mapping',
                       psnr_valid_db=rendered['mean']['psnr_valid_db'],
                       psnr_full_db=rendered['mean']['psnr_full_db'],
                       valid_psnr_frame_count=rendered['valid_psnr_frame_count'],
                       psnr_reason=None, wall_seconds=status['wall_seconds'],
                       stages=stages, render_evaluation_wall_seconds=rendered['evaluation_wall_seconds'],
                       timing_note='host timers can overlap; CUDA is not synchronized',
                       grid_note='direct 512x384 map render, same audited reference grid and mask')
        tracker.save_json(job / 'metrics.json', metrics)
        status['state'] = 'complete'
        tracker.save_json(job / 'status.json', status)
        print('COMPLETE', args.dataset, args.sequence, 'GPU', args.gpu,
              'frames', metrics['frame_count'], 'ATE_m', metrics['ate_se3_rmse_m'],
              'PSNR_valid', metrics['psnr_valid_db'], 'PSNR_full', metrics['psnr_full_db'], flush=True)
    except BaseException as exc:
        status.update(state='failed', error=repr(exc), traceback=traceback.format_exc())
        tracker.save_json(job / 'status.json', status)
        raise


def resources(state):
    old = tracker.load_optional(tracker.OLD_QUEUE)
    old_tum = tracker.load_optional(tracker.OLD_TUM)
    localization = tracker.load_optional(ROOT / 'queue-state.json')
    if old is None or old_tum is None or localization is None:
        raise RuntimeError('cannot verify other queues')
    cards = tracker.gpu_snapshot()
    for gpu, card in cards.items():
        own = [x for x in state['active'] if x['gpu'] == gpu]
        loc = [x for x in localization.get('active', []) if x['gpu'] == gpu]
        other = [x for x in old.get('active', []) if x['gpu'] == gpu]
        active = [x['dataset'] for x in own + loc] + ['bonn' for _ in other]
        if gpu == 3 and old_tum.get('status') == 'running':
            active.append('tum')
        owners = [x['pid'] for x in own + loc + other]
        foreign = any(not any(tracker.descendant(pid, owner) for owner in owners) for pid in card['pids'])
        card.update(active=active, foreign=foreign)
    localization_finished = localization.get('status') in ('complete', 'complete_with_failures')
    return cards, localization_finished


def queue():
    state_path = ROOT / 'mapping-queue-state.json'
    with (ROOT / 'mapping-queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = tracker.load_optional(state_path)
        if state is None:
            entries = json.loads(tracker.CONFIGS.read_text())['configs']
            state = {'status': 'running', 'pending': [
                {'dataset': e['dataset'], 'sequence': e['sequence'], 'attempt': 0}
                for e in entries if not e['smoke']], 'active': [], 'completed': [], 'failed': []}
        state.update(status='running', supervisor_pid=os.getpid())
        tracker.save_json(state_path, state)
        while state['pending'] or state['active']:
            for item in list(state['active']):
                if tracker.alive(item['pid']):
                    continue
                status = tracker.load_optional(Path(item['job']) / 'status.json')
                state['active'].remove(item)
                if status and status.get('state') == 'complete' and (Path(item['job']) / 'metrics.json').is_file():
                    state['completed'].append(item)
                    print('FINISHED', item, flush=True)
                else:
                    failure = dict(item, error=(status or {}).get('error', 'job exited before status was written'))
                    failure['retry_scheduled'] = item['attempt'] < 3
                    if failure['retry_scheduled']:
                        state['pending'].append({'dataset': item['dataset'], 'sequence': item['sequence'],
                                                 'attempt': item['attempt']})
                    state['failed'].append(failure)
                    print('FAILED', failure, flush=True)
                tracker.save_json(state_path, state)
            cards, localization_finished = resources(state)
            for item in list(state['pending']):
                if item['dataset'] == 'tum' and not localization_finished:
                    continue
                candidates = [(len(c['active']), -c['free'], gpu) for gpu, c in cards.items()
                              if tracker.can_place(item['dataset'], c['active'], c['free'],
                                                   foreign=c['foreign'], processes_present=bool(c['pids']))]
                if not candidates:
                    continue
                _, _, gpu = min(candidates)
                job = ROOT / 'mapping-jobs' / f"{item['dataset']}-{item['sequence']}-{uuid.uuid4().hex[:12]}"
                cmd = [str(PYTHON), str(Path(__file__).resolve()), 'job', '--dataset', item['dataset'],
                       '--sequence', item['sequence'], '--gpu', str(gpu), '--job', str(job)]
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
                active = dict(item, attempt=item['attempt'] + 1, gpu=gpu, pid=proc.pid, job=str(job),
                              free_mib_at_dispatch=cards[gpu]['free'],
                              cotenant_types=list(cards[gpu]['active']), gpu_pids=list(cards[gpu]['pids']))
                state['active'].append(active)
                state['pending'].remove(item)
                cards[gpu]['active'].append(item['dataset'])
                tracker.save_json(state_path, state)
                print('STARTED', active, flush=True)
            if state['pending'] or state['active']:
                time.sleep(15)
        state['status'] = ('complete_with_failures' if any(not x['retry_scheduled'] for x in state['failed'])
                           else 'complete')
        tracker.save_json(state_path, state)
        print('QUEUE', state['status'], 'completed', len(state['completed']), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('job')
    run.add_argument('--dataset', choices=('bonn', 'tum'), required=True)
    run.add_argument('--sequence', required=True)
    run.add_argument('--gpu', type=int, choices=tuple(tracker.GPUS), required=True)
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
