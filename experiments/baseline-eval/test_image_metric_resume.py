"""Regression coverage for rejecting incompatible cached image metrics."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('rescore', Path(__file__).with_name('rescore_baseline_image_metrics.py'))
rescore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rescore)


class ResumeProtocolTest(unittest.TestCase):
    def test_reuse_requires_complete_matching_dependencies(self):
        record = {'dataset': 'TUM', 'method': 'monogs', 'sequence': 'test'}
        dependencies = {'evaluator_sha256': 'code', 'common_grid_sha256': 'grid',
                        'psnr_source_sha256': 'psnr', 'ssim_source_sha256': 'ssim',
                        'alexnet_sha256': 'backbone', 'lpips_source_sha256': 'lpips',
                        'lpips_calibration_sha256': 'calibration'}
        good = {**record, **dependencies, 'status': 'complete', 'frame_count': 1,
                'source_manifest_sha256': 'manifest'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            path.write_text(json.dumps(good))
            with patch.object(rescore, 'load_manifest', return_value=(Path(directory), Path('manifest'), [{}])), \
                 patch.object(rescore, 'sha', return_value='manifest'):
                rescore.score(record, path, None, None, 4, dependencies)
                for field in (*dependencies, 'source_manifest_sha256', 'frame_count', 'status', 'method'):
                    with self.subTest(field=field):
                        invalid = dict(good)
                        invalid[field] = None
                        path.write_text(json.dumps(invalid))
                        with self.assertRaises(FileExistsError):
                            rescore.score(record, path, None, None, 4, dependencies)
                        self.assertEqual(json.loads(path.read_text()), invalid)


if __name__ == '__main__':
    unittest.main()
