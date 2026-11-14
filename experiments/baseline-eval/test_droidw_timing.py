import unittest

from timing_droidw import summarize_events


class StageTimingTests(unittest.TestCase):
    def test_overlapping_process_stages_stay_separate(self):
        events = [
            {'phase': 'tracking', 'event': 'start', 'id': 'a', 'pid': 1, 'mono_ns': 10},
            {'phase': 'incremental_mapping', 'event': 'start', 'id': 'b', 'pid': 2, 'mono_ns': 20},
            {'phase': 'tracking', 'event': 'end', 'id': 'a', 'pid': 1, 'mono_ns': 110, 'ok': True},
            {'phase': 'incremental_mapping', 'event': 'end', 'id': 'b', 'pid': 2, 'mono_ns': 120, 'ok': True},
        ]
        result = summarize_events(events)
        self.assertEqual(result['tracking']['count'], 1)
        self.assertAlmostEqual(result['tracking']['total_wall_seconds'], 1e-7)
        self.assertAlmostEqual(result['incremental_mapping']['total_wall_seconds'], 1e-7)

    def test_incomplete_or_failed_intervals_are_rejected(self):
        start = {'phase': 'final_refinement', 'event': 'start', 'id': 'a', 'pid': 1, 'mono_ns': 10}
        with self.assertRaises(ValueError):
            summarize_events([start])
        with self.assertRaises(ValueError):
            summarize_events([start, dict(start, event='end', mono_ns=20, ok=False)])


if __name__ == '__main__':
    unittest.main()
