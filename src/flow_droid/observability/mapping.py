"""Durable status/availability records for additional mapping observations."""
import json
from pathlib import Path
import time


class MappingObservationJournal:
    def __init__(self, output):
        self.output=Path(output)
        self.handle=(self.output/'observations.jsonl').open('x',buffering=1)

    def record(self, frame, status, **fields):
        self.handle.write(json.dumps(dict(frame_id=int(frame),status=status,
                                          wall_time_s=time.time(),**fields),allow_nan=False)+'\n')

    def selection(self, count, keyframes, extras):
        with (self.output/'observation_selection.jsonl').open('x') as handle:
            for frame in range(count):
                kind='keyframe' if frame in keyframes else 'additional' if frame in extras else 'not_mapped'
                handle.write(json.dumps(dict(frame_id=frame,kind=kind))+'\n')

    def close(self):
        self.handle.close()
