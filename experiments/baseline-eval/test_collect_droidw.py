import json
from pathlib import Path
import tempfile
import unittest

from collect_droidw import summarize


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.job = Path(self.tmp.name) / 'job'
        self.job.mkdir()
        (self.job / 'status.json').write_text(json.dumps({'state': 'complete', 'benchmark': True,
                                                          'runtime_warnings': []}))
        self.metrics = {'dataset': 'bonn', 'sequence': 'balloon', 'frame_count': 2,
                        'ate_se3_rmse_m': 0.1, 'official_ate_sim3_rmse_m': 0.05,
                        'official_sim3_scale': 1.2, 'wall_seconds': 3.0, 'phase_timers': []}
        (self.job / 'metrics.json').write_text(json.dumps(self.metrics))
        self.audit = {'results': [{'dataset': 'bonn', 'sequence': 'balloon', 'frame_count': 2},
                                  {'dataset': 'bonn', 'sequence': 'balloon2', 'frame_count': 4}]}
        self.state = {'status': 'running', 'completed': [{'dataset': 'bonn', 'sequence': 'balloon',
                                                          'gpu': 0, 'job': str(self.job)}],
                      'active': [], 'pending': [], 'failed': []}

    def test_partial_result_is_not_reported_as_dataset_mean(self):
        result = summarize(self.state, self.audit)
        self.assertEqual(result['rows'][0]['ate_se3_cm'], 10.0)
        self.assertNotIn('psnr_valid_db', result['rows'][0])
        self.assertNotIn('psnr_full_db', result['rows'][0])
        self.assertIsNone(result['datasets']['bonn']['mean_ate_se3_cm'])
        self.assertEqual(result['datasets']['bonn']['completed'], 1)

    def test_incomplete_or_duplicate_results_are_rejected(self):
        self.metrics['frame_count'] = 1
        (self.job / 'metrics.json').write_text(json.dumps(self.metrics))
        with self.assertRaises(ValueError):
            summarize(self.state, self.audit)
        self.metrics['frame_count'] = 2
        (self.job / 'metrics.json').write_text(json.dumps(self.metrics))
        self.state['completed'].append(self.state['completed'][0])
        with self.assertRaises(ValueError):
            summarize(self.state, self.audit)


if __name__ == '__main__':
    unittest.main()
