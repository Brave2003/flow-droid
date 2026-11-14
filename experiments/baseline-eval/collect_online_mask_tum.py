#!/usr/bin/env python3
"""Read-only progress and full-frame aggregation for the independent mask study."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111')
PY = '/home/brave/.local/share/flow-droid/env/bin/python'
FIELDS = {'psnr_valid': 'psnr_raw', 'psnr_full': 'psnr_raw_full',
          'ssim': 'ssim_raw', 'lpips': 'lpips_raw'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def process_identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().split()
        return (stat[2], stat[21])
    except (OSError, IndexError):
        return None


def alive(pid, start):
    current = process_identity(pid)
    return current is not None and current[0] != 'Z' and current[1] == start


def collect(plan):
    rows = []
    for item in plan['scenes'].values():
        scene, n = item['scene'], item['frames']
        for arm in ('none', 'yolo'):
            job = ROOT / 'jobs' / scene / arm
            result_path = job / 'result.json'
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if (result['status'] != 'complete' or result['scene'] != scene or result['arm'] != arm or
                        result['frames'] != n or not result['mask_validation']['all_masks_match']):
                    raise ValueError(f'invalid result metadata: {result_path}')
                evaluation = job / 'evaluation/attempt-001/output/metrics.json'
                trajectory = job / 'train/attempt-001/run' / scene / 'traj/est_poses_full.txt'
                if sha(evaluation) != result['metrics_sha256'] or sha(trajectory) != result['trajectory_sha256']:
                    raise ValueError(f'result source changed: {result_path}')
                report = json.loads(evaluation.read_text())
                frames = report['frames']
                if len(frames) != n or sorted(x['frame_id'] for x in frames) != list(range(n)):
                    raise ValueError(f'incomplete evaluation: {evaluation}')
                metric = {}
                for name, key in FIELDS.items():
                    values = [x[key] for x in frames if x.get(key) is not None]
                    if not values or not all(math.isfinite(x) for x in values):
                        raise ValueError(f'nonfinite or missing {name}: {evaluation}')
                    if name != 'psnr_valid' and len(values) != n:
                        raise ValueError(f'incomplete {name}: {evaluation}')
                    average = math.fsum(values) / len(values)
                    if abs(average - result['all_frames'][key]) > 1e-7:
                        raise ValueError(f'{name} does not match saved aggregate: {result_path}')
                    metric[name] = average
                metric['ate_common_cm'] = result['ate_common_cm']
                if not math.isfinite(metric['ate_common_cm']):
                    raise ValueError(f'nonfinite ATE: {result_path}')
                rows.append({'scene': scene, 'arm': arm, 'state': 'complete', 'frames': n,
                             'gpu': result['gpu'], 'metrics': metric, 'timing': result['timing'],
                             'result': str(result_path), 'result_sha256': sha(result_path)})
            else:
                failure = job / 'failure.json'
                state = 'failed' if failure.exists() else 'pending'
                for stage in ('evaluation', 'train', 'mask_cache'):
                    status = job / stage / 'attempt-001/worker_state.json'
                    if status.exists():
                        try:
                            current = json.loads(status.read_text())
                            if (current.get('status') == 'running' and current.get('supervisor_start') is not None and
                                    alive(current['supervisor_pid'], str(current['supervisor_start']))):
                                state = stage
                                break
                        except (json.JSONDecodeError, KeyError):
                            pass
                rows.append({'scene': scene, 'arm': arm, 'state': state,
                             'failure': str(failure) if failure.exists() else None})
    means = {}
    for arm in ('none', 'yolo'):
        complete = [x['metrics'] for x in rows if x['arm'] == arm and x['state'] == 'complete']
        if len(complete) == 6:
            means[arm] = {key: math.fsum(x[key] for x in complete) / 6 for key in complete[0]}
    return {'status': 'complete' if all(x['state'] == 'complete' for x in rows) else 'incomplete',
            'updated_unix': time.time(), 'completed': sum(x['state'] == 'complete' for x in rows),
            'expected': 12, 'dataset_means': means, 'records': rows,
            'protocol': 'six equally weighted TUM sequences per independent arm; valid/full PSNR, full-image SSIM/LPIPS and no-scale SE(3) ATE',
            'warning': 'Mapping masks do not replace tracker uncertainty. Historical U-only differs in source and evaluation settings.'}


def save(data):
    target = ROOT / 'independent-summary.json'
    tmp = ROOT / 'independent-summary.tmp'
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, target)


def monitor():
    plan = json.loads((ROOT / 'plan.json').read_text())
    workers = json.loads((ROOT / 'workers.json').read_text())['workers']
    workers.append(json.loads((ROOT / 'gpu1-handoff.json').read_text()))
    identities = [(x['pid'], process_identity(x['pid'])) for x in workers]
    while True:
        data = collect(plan)
        active = [pid for pid, identity in identities if identity is not None and alive(pid, identity[1])]
        data['active_worker_pids'] = active
        save(data)
        print(json.dumps({'status': data['status'], 'completed': data['completed'], 'active_workers': active}), flush=True)
        if data['status'] == 'complete' or not active:
            return
        time.sleep(30)


def start():
    lock = ROOT / 'collector.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()) + '\n')
    with (ROOT / 'workers/collector.log').open('xb') as log:
        process = subprocess.Popen([PY, '-u', str(Path(__file__).resolve()), 'monitor'], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    with (ROOT / 'collector.json').open('x') as f:
        json.dump({'pid': process.pid, 'started_unix': time.time()}, f)
        f.write('\n')
    print(json.dumps({'pid': process.pid, 'summary': str(ROOT / 'independent-summary.json')}), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('start', 'monitor', 'once'):
        raise SystemExit('usage: collect_online_mask_tum.py start|monitor|once')
    if sys.argv[1] == 'start':
        start()
    elif sys.argv[1] == 'monitor':
        monitor()
    else:
        plan = json.loads((ROOT / 'plan.json').read_text())
        print(json.dumps(collect(plan), indent=2))
