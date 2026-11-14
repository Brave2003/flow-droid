#!/usr/bin/env python3
"""Verify archived Flow-Droid image metrics against their full-frame sources."""
import hashlib
import json
from pathlib import Path
import sys

summary_path = Path(sys.argv[1])
summary = json.loads(summary_path.read_text())
records = []
for row in summary['records']:
    source = row['sources']['metrics']
    if source is None:
        job = json.loads((Path(row['sources']['eval_attempt']) / 'job.json').read_text())
        command = job['command']
        source = str(Path(command[command.index('--output') + 1]) / 'metrics.json')
    p = Path(source)
    raw = p.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != row['sources']['metrics_sha256']:
        raise ValueError(f'metric source changed: {p}')
    x = json.loads(raw)
    n = row['frame_count']
    if (x.get('frame_count') != n or len(x.get('frames', [])) != n or
            x.get('evaluated_frame_ids') != list(range(n)) or 'all input frames' not in x.get('protocol', '')):
        raise ValueError(f'incomplete full-frame source: {p}')
    mean = x['mean_all']
    matches = {}
    for field, keys in (('psnr_valid_depth_db', ('psnr_raw', 'psnr_observed')),
                        ('psnr_full_image_db', ('psnr_raw_full', 'psnr_observed_full')),
                        ('ssim', ('ssim_raw', 'ssim_observed')),
                        ('lpips', ('lpips_raw', 'lpips_observed'))):
        target = row['metrics'][field]
        matches[field] = [key for key in keys if mean.get(key) is not None and abs(mean[key] - target) < 1e-9]
        if not matches[field] or sum(frame.get(matches[field][0]) is not None for frame in x['frames']) != n:
            raise ValueError(f'missing coverage or no matching {field}: {p}')
    if (not str(x.get('lpips', '')).startswith('alexnet, full image') or
            x.get('metric_masks', {}).get('ssim_raw') != 'full image' or
            x.get('metric_masks', {}).get('ssim_observed') != 'full image'):
        raise ValueError(f'incompatible SSIM/LPIPS mask or model: {p}')
    records.append({'dataset': row['dataset'], 'scene': row['scene'], 'frame_count': n,
                    'metrics': row['metrics'], 'matches': matches, 'source': str(p), 'source_sha256': actual_hash})
result = {'status': 'complete', 'records': records, 'count': len(records),
          'scope': 'Checks saved all-frame metrics, SSIM mask, AlexNet LPIPS and source hashes; does not prove identical cameras or pixel-level inputs.'}
if len(records) != 15:
    raise ValueError('expected 15 Flow-Droid sequences')
out = Path(sys.argv[2])
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'status': result['status'], 'count': len(records), 'output': str(out)}))
