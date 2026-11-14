#!/usr/bin/env python3
"""Start the remaining baseline image-metric evaluations on physical GPU 1."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/brave/code/baselines-reval/image-metrics-20261111')
PY = '/home/brave/code/baselines-reval/monogs/env/bin/python'
command = [PY, '-u', str(ROOT / 'rescore.py'), '--inputs', str(ROOT / 'inputs.json'),
           '--output', str(ROOT / 'results'), '--device', 'cuda:0']
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '1', 'OMP_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
with (ROOT / 'start.lock').open('x') as f:
    f.write(str(os.getpid()) + '\n')
with (ROOT / 'worker.log').open('xb') as log:
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, env=env, start_new_session=True)
receipt = {'pid': process.pid, 'gpu': 1, 'started_unix': time.time(), 'command': command,
           'log': str(ROOT / 'worker.log'), 'results': str(ROOT / 'results')}
with (ROOT / 'launch.json').open('x') as f:
    json.dump(receipt, f, indent=2)
    f.write('\n')
print(json.dumps(receipt), flush=True)
