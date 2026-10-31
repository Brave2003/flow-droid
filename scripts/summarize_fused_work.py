"""Summarize retained per-node work and memory without inferring runtime speedup."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    path = args.run_dir / 'flow4d/mapping.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError('no mapping records')
    counts, phase_cuda_ms, phase_host_s = Counter(), Counter(), Counter()
    for row in rows:
        counts.update(row.get('work', {}).get('counts', {}))
        for phase in row.get('work', {}).get('phases', []):
            phase_cuda_ms[phase['name']] += phase['cuda_ms']
            phase_host_s[phase['name']] += phase['host_seconds']
    ids = [row['frame_id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate mapping node')
    encoded = json.dumps(ids, separators=(',', ':')).encode()
    segments = []
    for start, end in ((0, 110), (110, 220), (220, 330), (330, 439)):
        subset = [row for row in rows if start <= row['frame_id'] < end]
        work = Counter()
        for row in subset:
            work.update(row.get('work', {}).get('counts', {}))
        segments.append({'frame_range': [start, end], 'node_count': len(subset),
                         'counts': dict(work)})
    memory_keys = set().union(*(row.get('memory', {}) for row in rows))
    memory_max = {key: max(row.get('memory', {}).get(key, 0) for row in rows) for key in memory_keys}
    last = rows[-1]
    evidence_path = args.run_dir / 'flow4d/evidence_events.jsonl'
    evidence = Counter()
    if evidence_path.exists():
        for line in evidence_path.read_text().splitlines():
            event = json.loads(line)
            evidence['events'] += 1
            for key in ('unknown', 'reliable_rigid', 'nonrigid', 'promoted', 'extra_flow_calls'):
                evidence[key] += event.get(key, 0)
    result = {'node_ids': ids, 'node_count': len(ids),
              'node_ids_sha256': hashlib.sha256(encoded).hexdigest(),
              'endpoint_held_frame_ids': [i for i in range(439) if i < min(ids) or i > max(ids)],
              'interpolated_frame_ids': [i for i in range(min(ids), max(ids) + 1) if i not in set(ids)],
              'segments': segments,
              'updates': sum(row['iterations'] for row in rows),
              'mapping_node_seconds': sum(row['seconds'] for row in rows),
              'counts': dict(counts), 'phase_cuda_ms': dict(phase_cuda_ms),
              'phase_host_seconds': dict(phase_host_s),
              'memory_max_bytes': memory_max, 'final_memory_bytes': last.get('memory'),
              'final_static_gaussians': last['static_count'],
              'final_dynamic_gaussians': last['dynamic_count'],
              'evidence_event_totals': dict(evidence),
              'notes': ['flow_network_calls counts bidirectional backend calls',
                        'delayed_observation_flow_calls counts separate forward calls',
                        'evidence pixel totals count events, not unique pixels',
                        'priority scoring seconds are host enqueue time, not CUDA time']}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
