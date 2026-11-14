#!/usr/bin/env python3
"""Audit completed metrics once the independent collector exits."""
import json
import os
from pathlib import Path
import sys
import time

root = Path('/home/brave/code/baselines-reval/image-metrics-20261111')
launched = json.loads((root / 'collector-launch.json').read_text())
pid = launched['pid']
while True:
    try:
        state = Path(f'/proc/{pid}/stat').read_text().split()[2]
    except (OSError, IndexError):
        break
    if state == 'Z':
        break
    time.sleep(5)
if not (root / 'summary.json').exists():
    print('collector did not produce a complete summary:', flush=True)
    print((root / 'collector.log').read_text(), flush=True)
    raise SystemExit(1)
os.execv(sys.executable, [sys.executable, str(root / 'audit-batch.py'), str(root / 'provenance-audit.json')])
