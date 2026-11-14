#!/usr/bin/env python3
"""Collect baseline image metrics after the scorer exits."""
import json
import subprocess
from pathlib import Path

ROOT = Path('/home/brave/code/baselines-reval/image-metrics-20261111')
pid = json.loads((ROOT / 'launch.json').read_text())['pid']
with (ROOT / 'collector.log').open('xb') as log:
    proc = subprocess.Popen(['/home/brave/code/baselines-reval/monogs/env/bin/python',
                             str(ROOT / 'collect.py'), '--watch', str(pid)], cwd=ROOT,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
with (ROOT / 'collector-launch.json').open('x') as f:
    json.dump({'pid': proc.pid, 'watched_pid': pid}, f)
    f.write('\n')
print(json.dumps({'collector_pid': proc.pid, 'watched_pid': pid}), flush=True)
