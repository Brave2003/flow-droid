#!/usr/bin/env python3
"""Offload an unstarted TUM scene to GPU 1 without interrupting existing workers."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111')
DRIVER = ROOT / 'driver.py'
PY = '/home/brave/.local/share/flow-droid/env/bin/python'
SCENE = 'sitting_xyz'
FULL_SCENE = 'freiburg3_' + SCENE


def load_driver():
    spec = importlib.util.spec_from_file_location('campaign_driver', DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start():
    plan = json.loads((ROOT / 'plan.json').read_text())
    driver = load_driver()
    if plan['assignment']['0'][-1] != SCENE or driver.digest(DRIVER) != plan['driver_sha256']:
        raise RuntimeError('source assignment or driver has changed')
    driver.verify_source()
    if any((ROOT / 'jobs' / FULL_SCENE / arm).exists() for arm in ('none', 'yolo')):
        raise RuntimeError('target scene already started; refusing duplicate work')
    with (ROOT / 'gpu1-handoff.lock').open('x') as lock:
        lock.write(str(os.getpid()) + '\n')
    log = ROOT / 'workers' / 'gpu1-handoff.log'
    with log.open('xb') as output:
        process = subprocess.Popen([PY, '-u', str(Path(__file__).resolve()), 'worker'], cwd=driver.SOURCE,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    receipt = {'started_unix': time.time(), 'pid': process.pid, 'gpu': 1,
               'scene': FULL_SCENE, 'arms': ['none', 'yolo'], 'log': str(log),
               'driver_sha256': plan['driver_sha256'],
               'note': 'The original workers continue; completed result files cause them to skip this scene. '
                       'Attempt directories are exclusive if workers overlap.'}
    with (ROOT / 'gpu1-handoff.json').open('x') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    print(json.dumps(receipt), flush=True)


def worker():
    driver = load_driver()
    driver.ASSIGNMENT = {1: [SCENE]}
    driver.worker(1)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('start', 'worker'):
        raise SystemExit('usage: online_mask_gpu1_handoff.py start|worker')
    start() if sys.argv[1] == 'start' else worker()
