import json
from pathlib import Path
import tempfile
import unittest

from collect_mapping_droidw import summarize_mapping


class MappingCollectionTests(unittest.TestCase):
    def test_only_full_coverage_produces_dataset_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / 'job'
            job.mkdir()
            (job / 'status.json').write_text(json.dumps({'state': 'complete', 'benchmark': True,
                                                         'runtime_warnings': []}))
            metrics = {'dataset': 'bonn', 'sequence': 'balloon', 'frame_count': 2,
                       'ate_se3_rmse_m': 0.1, 'official_ate_sim3_rmse_m': 0.05,
                       'official_sim3_scale': 1.2, 'wall_seconds': 3.0, 'phase_timers': [],
                       'psnr_valid_db': 20.0, 'psnr_full_db': 19.0,
                       'valid_psnr_frame_count': 2, 'stages': {}}
            (job / 'metrics.json').write_text(json.dumps(metrics))
            audit = {'results': [{'dataset': 'bonn', 'sequence': 'balloon', 'frame_count': 2},
                                 {'dataset': 'bonn', 'sequence': 'balloon2', 'frame_count': 4}]}
            state = {'status': 'running', 'completed': [{'dataset': 'bonn', 'sequence': 'balloon',
                                                          'gpu': 0, 'job': str(job)}],
                     'active': [], 'pending': [], 'failed': []}
            summary = summarize_mapping(state, audit)
            self.assertEqual(summary['rows'][0]['psnr_valid_db'], 20.0)
            self.assertIsNone(summary['datasets']['bonn']['mean_psnr_valid_db'])
            complete = summarize_mapping(state, {'results': audit['results'][:1]})
            self.assertEqual(complete['datasets']['bonn']['mean_psnr_valid_db'], 20.0)
            self.assertEqual(complete['datasets']['bonn']['mean_psnr_full_db'], 19.0)
            metrics['valid_psnr_frame_count'] = 3
            (job / 'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaises(ValueError):
                summarize_mapping(state, audit)


if __name__ == '__main__':
    unittest.main()
