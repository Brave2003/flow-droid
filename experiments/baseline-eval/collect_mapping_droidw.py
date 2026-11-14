#!/usr/bin/env python3
"""Collect completed optional DROID-W mapping results, separate from tracking."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import time

from collect_droidw import ROOT, atomic_write, summarize


def summarize_mapping(state, audit):
    summary = summarize(state, audit)
    summary['protocol'] = {
        'method': 'official DROID-W with optional Gaussian mapping enabled',
        'trajectory': 'all associated frames; final BA and non-keyframe filling',
        'ate_se3': 'meters preserved; rigid alignment to shared local reference',
        'official_sim3': 'upstream first-frame-normalized reference, fitted scale',
        'psnr': 'direct 512x384 rendering, audited aligned depth and shared reference RGB mask',
        'time': 'host wall stages can overlap; CUDA not synchronized; GPU may be shared',
    }
    for row in summary['rows']:
        metrics = json.loads((Path(row['job']) / 'metrics.json').read_text())
        count = metrics['valid_psnr_frame_count']
        if not isinstance(count, int) or not 0 <= count <= row['frame_count']:
            raise ValueError(f'invalid valid-depth frame count: {row["job"]}')
        valid, full = metrics['psnr_valid_db'], metrics['psnr_full_db']
        if not isinstance(full, (int, float)) or not math.isfinite(full):
            raise ValueError(f'invalid full-frame PSNR: {row["job"]}')
        if ((count and (not isinstance(valid, (int, float)) or not math.isfinite(valid))) or
                (not count and valid is not None)):
            raise ValueError(f'invalid valid-depth PSNR: {row["job"]}')
        row.update(psnr_valid_db=valid, psnr_full_db=full,
                   valid_psnr_frame_count=count, stages=metrics['stages'])
    for name, info in summary['datasets'].items():
        selected = [x for x in summary['rows'] if x['dataset'] == name]
        complete = info['completed'] == info['expected']
        info['mean_psnr_valid_db'] = (statistics.fmean(x['psnr_valid_db'] for x in selected)
                                      if complete and all(x['psnr_valid_db'] is not None for x in selected)
                                      else None)
        info['mean_psnr_full_db'] = (statistics.fmean(x['psnr_full_db'] for x in selected)
                                     if complete else None)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        state = json.loads((ROOT / 'mapping-queue-state.json').read_text())
        audit = json.loads((ROOT / 'input-audit.json').read_text())
        result = summarize_mapping(state, audit)
        atomic_write(ROOT / 'mapping-results-summary.json', json.dumps(result, indent=2, allow_nan=False) + '\n')
        columns = ['dataset', 'sequence', 'frame_count', 'gpu', 'ate_se3_cm',
                   'official_ate_sim3_cm', 'psnr_valid_db', 'psnr_full_db',
                   'valid_psnr_frame_count', 'wall_seconds', 'job']
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['rows'])
        atomic_write(ROOT / 'mapping-results-summary.csv', stream.getvalue())
        print('MAPPING_SUMMARY', result['status'], 'completed', len(result['rows']), flush=True)
        if not args.watch or state['status'] in ('complete', 'complete_with_failures'):
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
