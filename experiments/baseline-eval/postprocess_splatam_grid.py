#!/usr/bin/env python3
"""Post-process completed SplaTAM TUM exports on the audited 512x384 grid."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/home/brave/code/baselines-reval')
QUEUE = BASE / 'splatam/queues/tum6-98aea426'
ROOT = BASE / 'splatam/postprocess-grid-20261110'
EVALUATOR = BASE / 'evaluator/common_grid.py'
PYTHON = BASE / 'splatam/env/bin/python'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    source = json.loads((QUEUE / 'queue_state.json').read_text())
    if source['status'] != 'complete':
        raise ValueError('the SplaTAM queue is not complete')
    state = {'status': 'running', 'completed': [], 'failed': [], 'evaluator_sha256': sha(EVALUATOR)}
    (ROOT / 'provenance.json').write_text(json.dumps({'script_sha256': sha(Path(__file__).resolve()),
                                                     'source_queue': str(QUEUE),
                                                     'queue_state_sha256': sha(QUEUE / 'queue_state.json'),
                                                     'evaluator_sha256': sha(EVALUATOR)}, indent=2) + '\n')
    jobs = sorted(p.parent for p in QUEUE.glob('*/metrics.json'))
    if len(jobs) != 5:
        raise ValueError(f'expected five completed SplaTAM jobs, found {len(jobs)}')
    for job in jobs:
        export = Path((job / 'export.path').read_text().strip()).resolve()
        native = json.loads((job / 'metrics.json').read_text())
        manifest = json.loads((export / 'manifest.json').read_text())
        if (native['source_manifest_sha256'] != sha(export / 'manifest.json')
                or native['frame_count'] != manifest['frame_count']):
            raise ValueError(f'input mismatch: {job}')
        out = ROOT / (job.name + '-common-grid-512.json')
        log = ROOT / (job.name + '.log')
        state['current'] = job.name
        (ROOT / 'state.json').write_text(json.dumps(state, indent=2) + '\n')
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
        with log.open('x') as f:
            proc = subprocess.run([str(PYTHON), str(EVALUATOR), '--export', str(export), '--output', str(out)],
                                  stdout=f, stderr=subprocess.STDOUT, env=env)
        record = {'sequence': job.name, 'export': str(export), 'output': str(out), 'log': str(log),
                  'exit_code': proc.returncode}
        if proc.returncode:
            state['failed'].append(record)
            continue
        result = json.loads(out.read_text())
        if result['frame_count'] != native['frame_count'] or result['valid_psnr_frame_count'] != native['valid_psnr_frame_count']:
            raise ValueError(f'output frame count mismatch: {out}')
        state['completed'].append(record)
        print('COMPLETED', job.name, json.dumps(result['mean']), flush=True)
    state.pop('current', None)
    state['status'] = 'complete_with_failures' if state['failed'] else 'complete'
    state['end_wall_ns'] = time.time_ns()
    (ROOT / 'state.json').write_text(json.dumps(state, indent=2) + '\n')


if __name__ == '__main__':
    main()
