import importlib.util
import hashlib
import json
import os
import tempfile
from pathlib import Path
import unittest


class ScheduleBonnTests(unittest.TestCase):
    def test_gpu_occupancy_and_tum_take_precedence(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        self.assertTrue(path.is_file(), 'Bonn scheduler is not implemented')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        place = module.can_place
        self.assertFalse(place('monogs', [], 32000, foreign=True, tum_complete=True))
        self.assertFalse(place('monogs', [], 32000, foreign=False, tum_complete=False))
        self.assertFalse(place('monogs', [], 19000, foreign=False, tum_complete=True))
        self.assertTrue(place('monogs', [], 30000, foreign=False, tum_complete=True))
        self.assertTrue(place('splatam', ['monogs'], 22000, foreign=False, tum_complete=True))
        self.assertFalse(place('monogs', ['monogs', 'splatam'], 22000, foreign=False, tum_complete=True))
        self.assertFalse(place('flow4dgs', ['monogs'], 22000, foreign=False, tum_complete=True))
        self.assertFalse(place('splatam', ['flow4dgs'], 22000, foreign=False, tum_complete=True))

    def test_light_bonn_can_share_one_known_tum_with_headroom(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        place = module.can_place
        self.assertTrue(place('splatam', ['tum'], 26000, foreign=False, tum_complete=False))
        self.assertFalse(place('splatam', ['tum'], 23000, foreign=False, tum_complete=False))
        self.assertFalse(place('splatam', ['tum'], 26000, foreign=True, tum_complete=False))
        self.assertFalse(place('splatam', ['tum', 'monogs'], 26000, foreign=False, tum_complete=False))
        self.assertFalse(place('flow4dgs', ['tum'], 26000, foreign=False, tum_complete=False))

    def test_excluded_gpu_is_never_a_candidate(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, 'candidate_gpus'), 'GPU exclusion policy missing')
        self.assertEqual(module.candidate_gpus({0: {}, 1: {}, 2: {}, 3: {}}, {0}), [1, 2, 3])
        self.assertEqual(module.candidate_gpus({0: {}, 1: {}}, {0, 1}), [])

    def test_completed_dynamic_smoke_does_not_need_light_runner_exit_field(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'status.json').write_text(json.dumps({
                'method': '4dgs', 'state': 'complete', 'benchmark': False,
            }))
            process = module.ExistingProcess(os.getpid(), '4dgs', directory)
            self.assertEqual(process.poll(), 0)

    def test_resume_accepts_only_intact_completed_benchmark(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, 'verify_completed_benchmark'), 'resume validation missing')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.py'
            source.write_text('original')
            (root / 'status.json').write_text(json.dumps({
                'method': 'splatam', 'sequence': 'balloon', 'state': 'complete',
                'benchmark': True, 'exit_code': 0,
            }))
            (root / 'associations.json').write_text(json.dumps({'target': [{}]}))
            metrics = json.dumps({'frame_count': 1, 'valid_psnr_frame_count': 1})
            (root / 'metrics.json').write_text(metrics)
            (root / 'common-grid-512.json').write_text(metrics)
            (root / 'provenance.json').write_text(json.dumps({
                'sha256': {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
            }))
            module.verify_completed_benchmark(root, 'splatam', 'balloon')
            source.write_text('changed')
            with self.assertRaises(ValueError):
                module.verify_completed_benchmark(root, 'splatam', 'balloon')

    def test_warning_smoke_receipt_requires_intact_evidence(self):
        path = Path(__file__).with_name('schedule_bonn.py')
        spec = importlib.util.spec_from_file_location('schedule_bonn', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, 'verify_warning_smoke'), 'warning smoke verification missing')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = root / 'training.log'
            evidence.write_text('original warning')
            receipt = root / 'acceptance.json'
            receipt.write_text(json.dumps({
                'state': 'validated_with_cuda_ipc_warning', 'benchmark': False,
                'method': '4dgs', 'sequence': 'synchronous', 'frame_count': 11,
                'source_job': str(root),
                'source_sha256': {str(evidence): hashlib.sha256(evidence.read_bytes()).hexdigest()},
            }))
            module.verify_warning_smoke(root, '4dgs', receipt)
            evidence.write_text('changed')
            with self.assertRaises(ValueError):
                module.verify_warning_smoke(root, '4dgs', receipt)


if __name__ == '__main__':
    unittest.main()
