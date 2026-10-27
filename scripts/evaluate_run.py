"""Recompute rigid-only tracking metrics alongside retained reconstruction.

Examples (from DROID-W):
  python scripts/evaluate_run.py --run-dir Outputs/run/bonn_balloon --system flow-droid
  python scripts/evaluate_run.py --flow4d-trajectory ../Flow4DGS-SLAM/results/run/plot/trj_final.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.flow_droid.evaluation.run_report import (
    evaluate_droid_run, evaluate_flow4d_json, reconstruction_reports,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run-dir', type=Path)
    source.add_argument('--flow4d-trajectory', type=Path)
    parser.add_argument('--system', choices=['flow-droid', 'droid-w'], default='flow-droid')
    parser.add_argument('--gt', type=Path, help='Reader-registered TUM GT, NOT raw unassociated groundtruth.txt')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame', type=int, help='Exclusive dataset frame ID')
    parser.add_argument('--output', type=Path, help='New JSON file; existing evidence is never overwritten')
    args = parser.parse_args()
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame <= args.start_frame):
        parser.error('expected 0 <= start-frame < end-frame')
    if args.output is not None and args.output.exists():
        parser.error('refusing to overwrite existing evaluation evidence')
    if args.flow4d_trajectory is not None:
        if args.gt is not None:
            parser.error('Flow4D JSON already contains its associated ground truth')
        report = {'system': 'flow4d', 'tracking': evaluate_flow4d_json(
            args.flow4d_trajectory, args.start_frame, args.end_frame),
            'reconstruction': reconstruction_reports(args.flow4d_trajectory.parent.parent, system='flow4d')}
    else:
        report = {'system': args.system, 'tracking': evaluate_droid_run(
            args.run_dir, args.gt, args.start_frame, args.end_frame),
            'reconstruction': reconstruction_reports(args.run_dir)}
    report['requested_frame_range'] = [args.start_frame, args.end_frame]
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open('x') as handle:
            handle.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
