#!/usr/bin/env python3
"""Collect complete per-sequence image scores without mixing evaluation protocols."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path('/home/brave/code/baselines-reval/image-metrics-20261111')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def collect():
    plan = json.loads((ROOT / 'inputs.json').read_text())['records']
    code_hash = digest(ROOT / 'rescore.py')
    groups = defaultdict(list)
    completed, missing = [], []
    for expected in plan:
        name = f"{expected['dataset']}-{expected['method']}-{expected['sequence']}.json"
        path = ROOT / 'results' / name
        if not path.is_file():
            missing.append(name)
            continue
        data = json.loads(path.read_text())
        if (data['status'] != 'complete' or data['frame_count'] != expected['frames']
                or len(data['frames']) != expected['frames'] or data['evaluator_sha256'] != code_hash
                or data['source_manifest_sha256'] != digest(expected['manifest'])
                or [row['frame_id'] for row in data['frames']] != list(range(expected['frames']))):
            raise ValueError(f'invalid or changed scoring result: {path}')
        for key in ('ssim', 'lpips'):
            values = [row[key] for row in data['frames']]
            if not all(math.isfinite(x) for x in values):
                raise ValueError(f'nonfinite {key}: {path}')
            if abs(math.fsum(values) / len(values) - data['mean'][key]) > 1e-8:
                raise ValueError(f'inconsistent {key} mean: {path}')
        if (abs(data['mean']['psnr_valid'] - expected['expected_valid_psnr']) > 1e-5 or
                abs(data['mean']['psnr_full'] - expected['expected_full_psnr']) > 1e-5):
            raise ValueError(f'PSNR changed: {path}')
        groups[(expected['dataset'], expected['method'])].append(data)
        completed.append({'dataset': expected['dataset'], 'method': expected['method'],
                          'sequence': expected['sequence'], 'result': str(path), 'sha256': digest(path),
                          'frames': data['frame_count'], 'mean': data['mean']})
    means = []
    for (dataset, method), rows in sorted(groups.items()):
        required = 9 if dataset == 'BONN' else 6
        if len(rows) == required:
            means.append({'dataset': dataset, 'method': method, 'sequences': len(rows),
                          'ssim': math.fsum(x['mean']['ssim'] for x in rows) / len(rows),
                          'lpips': math.fsum(x['mean']['lpips'] for x in rows) / len(rows)})
    return {'status': 'complete' if len(completed) == len(plan) and not missing else 'incomplete',
            'collected_unix': time.time(), 'expected': len(plan), 'completed': len(completed),
            'missing': missing, 'dataset_means': means, 'records': completed,
            'protocol': 'full-image SSIM and AlexNet LPIPS on common 512x384 grid; equal-sequence means',
            'warning': 'full-frame scores include mapping views; native render cameras and preprocessing differ'}


def alive(pid, start):
    try:
        parts = Path(f'/proc/{pid}/stat').read_text().split()
        return parts[2] != 'Z' and parts[21] == start
    except (OSError, IndexError):
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', type=int)
    args = parser.parse_args()
    if args.watch is not None:
        try:
            start = Path(f'/proc/{args.watch}/stat').read_text().split()[21]
        except (OSError, IndexError):
            start = None
        while start is not None and alive(args.watch, start):
            time.sleep(15)
    result = collect()
    output = ROOT / ('summary.json' if result['status'] == 'complete' else 'incomplete.json')
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'completed': result['completed'],
                      'expected': result['expected'], 'output': str(output)}), flush=True)
