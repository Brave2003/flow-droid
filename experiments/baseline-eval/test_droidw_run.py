import math
import tempfile
from pathlib import Path
import unittest

from run_droidw import (validate_trajectory, can_place, check_tracker_log,
                        old_queue_has_no_runnable, BONN_SCENES)


class TrajectoryValidationTests(unittest.TestCase):
    def test_full_ordered_finite_rows_are_accepted(self):
        validate_trajectory([[0, 0, 0, 0, 0, 0, 0, 1],
                             [1, 1, 2, 3, 0, 0, 0, 1],
                             [2, 2, 3, 4, 0, 0, 0, 1]], 3)

    def test_missing_reordered_or_nonfinite_frames_are_rejected(self):
        rows = [[0, 0, 0, 0, 0, 0, 0, 1], [1, 1, 2, 3, 0, 0, 0, 1]]
        for invalid, expected in ((rows, 3), (rows[::-1], 2),
                                  ([[0, math.nan, 0, 0, 0, 0, 0, 1]], 1)):
            with self.subTest(invalid=invalid, expected=expected):
                with self.assertRaises(ValueError):
                    validate_trajectory(invalid, expected)


class TrackerLogTests(unittest.TestCase):
    def test_child_traceback_is_failure_even_if_parent_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'train.log'
            log.write_text('CUDA IPC warning\\n')
            check_tracker_log(log)
            log.write_text('Traceback (most recent call last):\\n')
            with self.assertRaises(RuntimeError):
                check_tracker_log(log)


class PlacementTests(unittest.TestCase):
    def test_bonn_may_share_only_one_known_bonn_with_headroom(self):
        self.assertTrue(can_place('bonn', ['bonn'], 25000, foreign=False))
        self.assertTrue(can_place('bonn', ['bonn'], 23000, foreign=False))
        self.assertFalse(can_place('bonn', ['bonn'], 19999, foreign=False))
        self.assertFalse(can_place('bonn', ['bonn', 'bonn'], 30000, foreign=False))
        self.assertFalse(can_place('bonn', ['bonn'], 30000, foreign=True))
        self.assertFalse(can_place('bonn', ['tum'], 30000, foreign=False))
        self.assertFalse(can_place('bonn', ['bonn'], 30000, foreign=False, processes_present=False))

    def test_tum_requires_an_unoccupied_gpu(self):
        self.assertTrue(can_place('tum', [], 30000, foreign=False))
        self.assertFalse(can_place('tum', ['bonn'], 30000, foreign=False))
        self.assertFalse(can_place('tum', [], 30000, foreign=True))
        self.assertFalse(can_place('tum', [], 10000, foreign=False))


class PriorQueueTests(unittest.TestCase):
    def test_tum_may_use_idle_gpu_when_every_runnable_bonn_job_is_accounted_for(self):
        old = {'status': 'running', 'smokes_passed': ['4dgs', 'splatam'],
               'smokes_pending': [], 'failed_methods': {'monogs': 'previous failure'},
               'completed': ([{'method': '4dgs', 'sequence': x} for x in BONN_SCENES[:-2]] +
                             [{'method': 'splatam', 'sequence': x} for x in BONN_SCENES]),
               'active': [{'method': '4dgs', 'sequence': x} for x in BONN_SCENES[-2:]]}
        self.assertTrue(old_queue_has_no_runnable(old))
        old['active'].pop()
        self.assertFalse(old_queue_has_no_runnable(old))
        old['active'].append({'method': '4dgs', 'sequence': BONN_SCENES[-1]})
        old['smokes_pending'].append('flow4dgs')
        self.assertFalse(old_queue_has_no_runnable(old))


if __name__ == '__main__':
    unittest.main()
