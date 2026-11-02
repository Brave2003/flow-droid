"""Synchronous, immutable per-input causal pose journal and run provenance."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from ..evaluation.trajectory import validate_poses


class CausalPoseJournal:
    def __init__(self, output, config):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.handle = (self.output/'causal_trajectory.jsonl').open('x')
        self.counts, self.timings = Counter(), []
        self.last_frame, self.pending = -1, None
        self.started = time.perf_counter()
        root = Path(__file__).resolve().parents[3]
        paths = ['src/tracker.py','src/trajectory_filler.py','src/motion_filter.py',
                 'src/depth_video.py','src/factor_graph.py','src/utils/datasets.py',
                 'src/flow_droid/tracking/causal_pose.py','src/flow_droid/tracking/depth_prior.py',
                 'src/flow_droid/tracking/flow_initialization.py',
                 'src/flow_droid/tracking/geometric_frontend.py','src/flow_droid/tracking/rigid_geometry.py',
                 'src/flow_droid/tracking/localization_runtime.py','src/flow_droid/mapping/u2d_flow.py',
                 'src/flow_droid/observability/trajectory.py','src/flow_droid/evaluation/run_report.py',
                 'src/flow_droid/evaluation/trajectory.py']
        self.metadata = {'schema':'flow-droid.causal.v1','status':'running','config':config,
                         'ground_truth_used':False,'pose_convention':'C2W, meters',
                         'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                         'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                         'source_hashes':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in paths}}
        self._save_metadata()

    def _save_metadata(self):
        path = self.output/'causal_metadata.json'
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(self.metadata,indent=2,allow_nan=False))
        temp.replace(path)

    def begin_frame(self, frame):
        if self.pending is not None or frame <= self.last_frame:
            raise ValueError('causal journal frames must be strictly increasing')
        self.pending = int(frame)

    def record(self, frame, status, c2w, references, seconds, **details):
        if frame <= self.last_frame or (self.pending is not None and self.pending != frame):
            raise ValueError('duplicate or out-of-order causal frame')
        if status not in ('warmup','tracked_local','tracked_keyframe','failed'):
            raise ValueError('unknown causal frame status')
        tracked = status.startswith('tracked_')
        if tracked != (c2w is not None):
            raise ValueError('only tracked frames may have a pose')
        if any(reference >= frame or reference < 0 for reference in references):
            raise ValueError('local references must be past input frames')
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid tracking duration')
        pose = validate_poses(np.asarray(c2w)[None])[0].tolist() if tracked else None
        row = {'frame_id':int(frame),'status':status,'c2w':pose,'references':list(references),
               'tracking_seconds':float(seconds),**details}
        self.handle.write(json.dumps(row,allow_nan=False)+'\n')
        self.handle.flush()
        self.last_frame, self.pending = int(frame), None
        self.counts[status] += 1
        self.timings.append(seconds)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        incomplete = self.pending is not None and exc is None
        if incomplete:
            exc = RuntimeError('incomplete frame in causal journal')
        if self.pending is not None:
            self.record(self.pending,'failed',None,[],0.,error=str(exc) if exc else 'incomplete frame')
        self.handle.close()
        self.metadata.update(status=('complete' if exc is None else 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'),
                             counts=dict(self.counts),wall_seconds=time.perf_counter()-self.started,
                             mean_tracking_seconds=float(np.mean(self.timings)) if self.timings else None,
                             p95_tracking_seconds=float(np.percentile(self.timings,95)) if self.timings else None)
        import torch
        device = self.metadata['config'].get('device','cpu')
        if str(device).startswith('cuda') and torch.cuda.is_available():
            self.metadata['peak_torch_cuda_bytes'] = torch.cuda.max_memory_allocated(device)
        self._save_metadata()
        if incomplete:
            raise exc
