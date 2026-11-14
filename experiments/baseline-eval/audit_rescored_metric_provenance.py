#!/usr/bin/env python3
"""Check recorded dependencies across the completed 5090 image-metric batch."""
import hashlib
import json
from pathlib import Path
import sys
import lpips
import torch

ROOT = Path('/home/brave/code/baselines-reval/image-metrics-20261111')
EVALUATOR = Path('/home/brave/code/baselines-reval/evaluator')
SOURCE = Path('/home/brave/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111/source')


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

summary = json.loads((ROOT / 'summary.json').read_text())
if summary['status'] != 'complete' or summary['expected'] != 60 or summary['completed'] != 60:
    raise ValueError('incomplete baseline metric batch')
package = Path(lpips.__file__).resolve().parent
files = {'evaluator_sha256': ROOT / 'rescore.py', 'common_grid_sha256': EVALUATOR / 'common_grid.py',
         'ssim_source_sha256': SOURCE / 'src/flow_droid/mapping/reference/loss_utils.py',
         'alexnet_sha256': Path(torch.hub.get_dir()) / 'checkpoints' / 'alexnet-owt-7be5be79.pth'}
expected = {key: sha(path) for key, path in files.items()}
for record in summary['records']:
    path = Path(record['result'])
    if sha(path) != record['sha256']:
        raise ValueError(f'result changed since collection: {path}')
    score = json.loads(path.read_text())
    for key, value in expected.items():
        if score.get(key) != value:
            raise ValueError(f'inconsistent dependency {key}: {path}')
launch = json.loads((ROOT / 'launch.json').read_text())
extra = {'psnr_source': EVALUATOR / 'metrics.py', 'lpips_source': package / 'lpips.py',
         'lpips_calibration': package / 'weights' / 'v0.1' / 'alex.pth'}
observations = {key: {'path': str(path), 'sha256': sha(path), 'mtime_unix': path.stat().st_mtime,
                      'mtime_before_batch_start': path.stat().st_mtime <= launch['started_unix']}
                for key, path in extra.items()}
result = {'status': 'complete', 'result_count': len(summary['records']),
          'recorded_dependencies_sha256': expected, 'unrecorded_dependencies_current': observations,
          'warning': 'Current files and mtimes do not prove the bytes used by historical Flow-Droid runs; '
                     'the original scorer did not save LPIPS calibration or PSNR-source hashes per result.'}
out = Path(sys.argv[1])
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'status': result['status'], 'results_checked': result['result_count'],
                  'unrecorded_deps_predate_start': all(x['mtime_before_batch_start'] for x in observations.values()),
                  'output': str(out)}), flush=True)
