"""Compare dynamic-baseline and Flow-Droid BONN RGB/depth/pose associations.

Run inside the isolated Flow4DGS or 4DGS environment, not inside a training
process. This reads input lists and candidate code but never writes datasets.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('method', choices=('flow4dgs', '4dgs'))
args = p.parse_args()
base = Path('/home/brave/code/baselines-reval/bonn-candidates') / args.method / 'code'
flow = Path('/home/brave/code/Flow-Droid-live')
sys.path.insert(0, str(base))
sys.path.insert(1, str(flow))
from utils.dataset import TUMParser
from src.utils.datasets import TUM_RGBD

names = ['balloon', 'balloon2', 'person_tracking', 'person_tracking2',
         'placing_nonobstructing_box', 'placing_nonobstructing_box2',
         'placing_nonobstructing_box3', 'synchronous', 'synchronous2']


def triples(parser, root, pose_skip):
    rgb = parser.parse_list(str(root / 'rgb.txt'))
    depth = parser.parse_list(str(root / 'depth.txt'))
    pose = parser.parse_list(str(root / 'groundtruth.txt'), skiprows=pose_skip)
    times = [a[:, 0].astype(np.float64) for a in (rgb, depth, pose)]
    pairs = parser.associate_frames(*times)
    if not pairs:
        raise ValueError(f'no associated frames in {root}')
    selected = [pairs[0]]
    for pair in pairs[1:]:
        if times[0][pair[0]] - times[0][selected[-1][0]] > 1.0 / 60:
            selected.append(pair)
    return [(str(rgb[i, 0]), str(depth[j, 0]), str(pose[k, 0])) for i, j, k in selected], [
        (os.path.realpath(root / rgb[i, 1]), os.path.realpath(root / depth[j, 1]))
        for i, j, _ in selected
    ]


for name in names:
    root = Path('/home/brave/code/Flow-Droid-data/BONN') / ('rgbd_bonn_' + name)
    native = TUMParser(str(root), bonn_protocol=True)
    reference = TUM_RGBD.__new__(TUM_RGBD)
    native_triples, native_paths = triples(native, root, pose_skip=1)
    reference_triples, reference_paths = triples(reference, root, pose_skip=0)
    if native_triples != reference_triples or native_paths != reference_paths:
        raise ValueError(f'{args.method} {name}: RGB/depth/GT associations differ')
    loader_paths = [(os.path.realpath(a), os.path.realpath(b)) for a, b in zip(native.color_paths, native.depth_paths)]
    if loader_paths != native_paths:
        raise ValueError(f'{args.method} {name}: associations differ from actual loader')
    print(f'{args.method} {name}: {len(native_triples)} RGB/depth/GT triples match')
