#!/usr/bin/env python3
"""Aggregate the documented 15-sequence 5090 runtime records by method."""
import hashlib
import json
import math
from pathlib import Path
import sys

SOURCE = Path(__file__).with_name('results-5090-complete.json')
METHODS = ('monogs', 'splatam', '4dgs', 'flow4dgs', 'flow-droid')


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def aggregate():
    source_bytes = SOURCE.read_bytes()
    source = json.loads(source_bytes)
    records = source['records']
    baseline = {(x['dataset'], x['sequence']): x['frames'] for x in records if x['method'] == 'flow-droid'}
    if (len(baseline) != 15 or sum(x[0] == 'BONN' for x in baseline) != 9 or
            sum(x[0] == 'TUM' for x in baseline) != 6 or sum(baseline.values()) != 10097):
        raise ValueError('unexpected Flow-Droid sequence or frame coverage')
    results = []
    for method in METHODS:
        rows = [x for x in records if x['method'] == method]
        counts = {(x['dataset'], x['sequence']): x['frames'] for x in rows}
        if len(rows) != 15 or counts != baseline:
            raise ValueError(f'inconsistent sequence or frame coverage: {method}')
        run_key = 'child_pipeline_excl_import_s' if method == '4dgs' else 'train_process_s'
        if not all(finite(x['mapping_s']) and finite(x[run_key]) and x['frames'] > 0 for x in rows):
            raise ValueError(f'missing mapping or run timing: {method}')
        refinement = [x['refinement_s'] for x in rows]
        if all(finite(x) for x in refinement):
            mean_refinement = math.fsum(refinement) / len(refinement)
        elif all(x is None for x in refinement):
            mean_refinement = None
        else:
            raise ValueError(f'partial final-refinement coverage: {method}')
        entries = [{'dataset': x['dataset'], 'sequence': x['sequence'], 'frames': x['frames'],
                    'mapping_s': x['mapping_s'], 'final_refinement_s': x['refinement_s'],
                    'run_s': x[run_key], 'source_job': x['source_job'],
                    'timing_note': x['timing_note']} for x in rows]
        results.append({'method': method, 'sequence_count': len(rows), 'frame_count': sum(counts.values()),
                        'mapping_mean_s_per_frame': math.fsum(x['mapping_s'] / x['frames'] for x in rows) / len(rows),
                        'refinement_mean_s_per_sequence': mean_refinement,
                        'run_mean_s_per_frame': math.fsum(x[run_key] / x['frames'] for x in rows) / len(rows),
                        'run_source_field': run_key, 'records': entries})
    return {'status': 'complete', 'source': str(SOURCE), 'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
            'aggregation': 'divide each mapping and run time by its input frames, then equally average 15 sequences; final refinement is average seconds per sequence',
            'limitations': ['recorded mapping intervals have method-specific boundaries, can overlap tracking or include waiting',
                            'GPU sharing and workloads differ; not an isolated speed or throughput benchmark',
                            '4DGS run uses the post-import child pipeline for all 15 sequences to exclude a paused launcher; other methods use the recorded process interval',
                            'SplaTAM has no separately recorded final-refinement phase; null is not zero',
                            'separate independent full-frame evaluation is not added; method-specific internal evaluation or export may remain in recorded run intervals'],
            'results': results}


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: aggregate_runtime_comparison.py OUTPUT.json')
    result = aggregate()
    with Path(sys.argv[1]).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'methods': len(result['results']), 'output': sys.argv[1]}))
