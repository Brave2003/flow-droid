#!/usr/bin/env python3
"""Summarize completed, audited DROID-W runs without counting partial jobs."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT = Path('/home/brave/code/baselines-reval/droid-w')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def summarize(state, audit):
    expected = {(x['dataset'], x['sequence']): x['frame_count'] for x in audit['results']}
    if len(expected) != len(audit['results']):
        raise ValueError('duplicate audited sequence')
    rows, seen = [], set()
    for item in state['completed']:
        key = (item['dataset'], item['sequence'])
        if key in seen or key not in expected:
            raise ValueError(f'duplicate or unexpected completed sequence: {key}')
        seen.add(key)
        job = Path(item['job'])
        metrics_path, status_path = job / 'metrics.json', job / 'status.json'
        metrics = json.loads(metrics_path.read_text())
        status = json.loads(status_path.read_text())
        if (status.get('state') != 'complete' or not status.get('benchmark') or
                (metrics.get('dataset'), metrics.get('sequence')) != key or
                metrics.get('frame_count') != expected[key]):
            raise ValueError(f'incomplete or mismatched result: {job}')
        ate = float(metrics['ate_se3_rmse_m'])
        sim3 = float(metrics['official_ate_sim3_rmse_m'])
        wall = float(metrics['wall_seconds'])
        if not all(math.isfinite(v) and v >= 0 for v in (ate, sim3, wall)):
            raise ValueError(f'invalid numeric result: {job}')
        rows.append({'dataset': key[0], 'sequence': key[1], 'frame_count': expected[key],
                     'gpu': item['gpu'], 'ate_se3_cm': ate * 100,
                     'official_ate_sim3_cm': sim3 * 100,
                     'official_sim3_scale': metrics['official_sim3_scale'],
                     'wall_seconds': wall, 'phase_timers': metrics['phase_timers'],
                     'runtime_warnings': status.get('runtime_warnings', []),
                     'job': str(job), 'metrics_sha256': sha256(metrics_path),
                     'status_sha256': sha256(status_path)})
    order = {key: i for i, key in enumerate(expected)}
    rows.sort(key=lambda row: order[(row['dataset'], row['sequence'])])
    datasets = {}
    for name in dict.fromkeys(key[0] for key in expected):
        expected_count = sum(key[0] == name for key in expected)
        selected = [row for row in rows if row['dataset'] == name]
        datasets[name] = {'completed': len(selected), 'expected': expected_count,
                          'mean_ate_se3_cm': (statistics.fmean(row['ate_se3_cm'] for row in selected)
                                              if len(selected) == expected_count else None)}
    return {'status': state['status'], 'protocol': {
                'trajectory': 'all associated frames; final BA and non-keyframe filling',
                'ate_se3': 'meters preserved, rigid SE(3) alignment to shared local reference',
                'official_sim3': 'upstream first-frame-normalized reference, fitted scale',
                'measurement_scope': 'ATE only',
                'time': 'host wall times and potentially overlapping upstream stage timers; GPU can be shared'},
            'datasets': datasets, 'rows': rows, 'active': state['active'],
            'pending': state['pending'], 'failed_attempts': state['failed']}


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        state = json.loads((ROOT / 'queue-state.json').read_text())
        audit = json.loads((ROOT / 'input-audit.json').read_text())
        summary = summarize(state, audit)
        atomic_write(ROOT / 'results-summary.json', json.dumps(summary, indent=2, allow_nan=False) + '\n')
        columns = ['dataset', 'sequence', 'frame_count', 'gpu', 'ate_se3_cm',
                   'official_ate_sim3_cm', 'official_sim3_scale', 'wall_seconds', 'job']
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summary['rows'])
        atomic_write(ROOT / 'results-summary.csv', text.getvalue())
        print('SUMMARY', summary['status'], 'completed', len(summary['rows']), flush=True)
        if not args.watch or state['status'] in ('complete', 'complete_with_failures'):
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
