import unittest

from parallel_tum_gpu01 import reservation_safe, should_hold_supervisor, validate_adoption


class ReservationTests(unittest.TestCase):
    def test_rejects_completed_or_running_targets(self):
        self.assertTrue(reservation_safe('sitting_xyz', set(), 'walking_xyz'))
        self.assertFalse(reservation_safe('sitting_xyz', {'sitting_xyz'}, 'walking_xyz'))
        self.assertFalse(reservation_safe('sitting_xyz', set(), 'sitting_xyz'))

    def test_holds_before_the_existing_queue_can_reach_reserved_sequences(self):
        self.assertFalse(should_hold_supervisor('4dgs', 'walking_static', True))
        self.assertTrue(should_hold_supervisor('4dgs', 'walking_rpy', True))
        self.assertTrue(should_hold_supervisor('4dgs', 'sitting_xyz', True))
        self.assertFalse(should_hold_supervisor('4dgs', 'sitting_xyz', False))

    def test_adoption_rejects_duplicate_gpu_or_sequence(self):
        jobs = [{'gpu': 0, 'sequence': 'sitting_rpy', 'worker_pid': 10},
                {'gpu': 1, 'sequence': 'sitting_xyz', 'worker_pid': 11},
                {'gpu': 2, 'sequence': 'sitting_static', 'worker_pid': 12}]
        validate_adoption(jobs)
        with self.assertRaises(ValueError):
            validate_adoption(jobs + [{'gpu': 2, 'sequence': 'walking_static', 'worker_pid': 13}])
        with self.assertRaises(ValueError):
            validate_adoption(jobs + [{'gpu': 3, 'sequence': 'sitting_static', 'worker_pid': 14}])


if __name__ == '__main__':
    unittest.main()
