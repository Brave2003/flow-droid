import json
from pathlib import Path
import tempfile
import unittest

from run_droidw_mapping import require_stages, save_trajectory_timing


class MappingStagesTests(unittest.TestCase):
    def test_required_stages_must_have_completed(self):
        names = ('tracking', 'incremental_mapping_including_wait', 'mapping_initialization',
                 'mapping_frame_update', 'final_refinement')
        stages = {name: {'count': 1, 'total_wall_seconds': 1.0} for name in names}
        require_stages(stages)
        del stages['final_refinement']
        with self.assertRaises(ValueError):
            require_stages(stages)
        stages['final_refinement'] = {'count': 0, 'total_wall_seconds': 0}
        with self.assertRaises(ValueError):
            require_stages(stages)


    def test_trajectory_survives_a_later_render_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = {'ate_se3_rmse_m': 0.1, 'psnr_valid_db': None, 'psnr_full_db': None}
            stages = {'tracking': {'count': 1, 'total_wall_seconds': 2.0}}
            save_trajectory_timing(Path(tmp), metrics, stages, 5.0)
            saved = json.loads((Path(tmp) / 'trajectory-timing.json').read_text())
            self.assertEqual(saved['ate_se3_rmse_m'], 0.1)
            self.assertIsNone(saved['psnr_valid_db'])
            self.assertEqual(saved['stages'], stages)


if __name__ == '__main__':
    unittest.main()
