"""Immutable online map-refined poses, independent of final map completion."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time


class RefinedPoseJournal:
    def __init__(self, output, config):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.handle = (self.output / 'refined_trajectory.jsonl').open('x')
        self.last_frame, self.counts = -1, Counter()
        self.started = time.perf_counter()
        root = Path(__file__).resolve().parents[3]
        paths = ['src/tracker.py', 'src/trajectory_filler.py', 'src/depth_video.py',
                 'src/factor_graph.py', 'src/utils/datasets.py',
                 'src/motion_filter.py', 'src/frontend.py',
                 'src/flow_droid/tracking/causal_pose.py',
                 'src/flow_droid/tracking/flow_initialization.py',
                 'src/flow_droid/tracking/geometric_frontend.py',
                 'src/flow_droid/tracking/rigid_geometry.py',
                 'src/flow_droid/tracking/localization_runtime.py',
                 'src/flow_droid/tracking/depth_prior.py',
                 'src/flow_droid/observability/trajectory.py',
                 'src/flow_droid/observability/refined.py',
                 'src/flow_droid/mapping/causal_tracking.py',
                 'src/flow_droid/mapping/flow4d_mapper.py',
                 'src/flow_droid/mapping/flow4d_backend.py',
                 'src/flow_droid/mapping/prebirth_pose.py',
                 'src/flow_droid/mapping/delayed.py',
                 'src/flow_droid/mapping/u2d_runtime.py',
                 'src/flow_droid/mapping/reference/renderer.py']
        self.metadata = dict(schema='flow-droid.refined.v1', status='running',
            completion_scope='online_per_input_journal_only',
            pose_convention='C2W, meters', ground_truth_used=False, config=config,
            commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            source_hashes={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths})
        self._save()

    def _save(self):
        path = self.output / 'refined_metadata.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)

    def record(self, row):
        if row['frame_id'] <= self.last_frame:
            raise ValueError('duplicate or out-of-order refined frame')
        self.handle.write(json.dumps(row, allow_nan=False) + '\n')
        self.handle.flush()
        self.last_frame = row['frame_id']
        self.counts[row['status']] += 1

    def finish(self, expected_inputs):
        count = sum(self.counts.values())
        if count != expected_inputs or self.last_frame != expected_inputs - 1:
            raise ValueError('incomplete refined input journal')
        self.metadata.update(status='complete', expected_inputs=int(expected_inputs),
                             counts=dict(self.counts), total_records=count,
                             wall_seconds=time.perf_counter() - self.started)
        self._save()

    def close(self):
        if self.handle.closed:
            return
        self.handle.close()
        if self.metadata['status'] == 'running':
            self.metadata['status'] = 'failed'
        self.metadata.update(counts=dict(self.counts), total_records=sum(self.counts.values()),
                             wall_seconds=time.perf_counter() - self.started)
        self._save()
