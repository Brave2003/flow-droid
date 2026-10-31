"""Verify frozen training sources and stages across the four completed maps."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs=4, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    reference = None
    records = []
    for root in args.run_dirs:
        stages = []
        for name, refined in (('before_refine.pt', False), ('flow4d_map.pt', True)):
            path = root / 'flow4d' / name
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            saved = torch.load(path, map_location='cpu')
            hashes = saved['source_hashes']
            if saved['nframes'] != 439 or saved['refinement_completed'] != refined:
                raise ValueError(f'incorrect horizon or refinement stage: {path}')
            if reference is None:
                reference = hashes
            elif hashes != reference:
                raise ValueError(f'training source hashes differ: {path}')
            stages.append({'path': str(path), 'sha256': digest.hexdigest(),
                           'nframes': saved['nframes'], 'refinement_completed': refined,
                           'node_ids': saved['kf_list'], 'source_commit': saved['source_commit']})
            del saved
        if stages[0]['node_ids'] != stages[1]['node_ids']:
            raise ValueError(f'node IDs differ by stage: {root}')
        records.append(stages)
    args.output.write_text(json.dumps({'training_source_hashes': reference, 'arms': records},
                                      indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
