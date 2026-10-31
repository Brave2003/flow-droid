"""Compare actual refinement view sequences and counts across four arms."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs=4, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    sequences = []
    for root in args.run_dirs:
        rows = [json.loads(line) for line in (root / 'flow4d/refinement.jsonl').read_text().splitlines()]
        if len(rows) != 1500 or [row['iteration'] for row in rows] != list(range(1, 1501)):
            raise ValueError(f'expected exactly 1,500 refinement iterations: {root}')
        sequences.append([row['frame_ids'] for row in rows])
    records = []
    for root, sequence in zip(args.run_dirs, sequences):
        digest = hashlib.sha256(json.dumps(sequence, separators=(',', ':')).encode()).hexdigest()
        records.append({'run_dir': str(root), 'steps': len(sequence), 'view_sequence_sha256': digest,
                        'steps_matching_base': sum(a == b for a, b in zip(sequences[0], sequence))})
    args.output.write_text(json.dumps({'arms': records}, indent=2))


if __name__ == '__main__':
    main()
