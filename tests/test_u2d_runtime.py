import multiprocessing as mp
import tempfile
from pathlib import Path
import time
import unittest

from src.flow_droid.mapping.u2d_runtime import (validate_config, validate_output,
                                             validate_flow4d_refinement, wait_for_children)


def fail_child():
    raise SystemExit(3)


def sleeping_child():
    time.sleep(30)


class RuntimeTests(unittest.TestCase):
    def test_failed_mapper_cannot_leave_tracker_waiting(self):
        ctx = mp.get_context('spawn')
        children = [ctx.Process(target=fail_child), ctx.Process(target=sleeping_child)]
        for child in children:
            child.start()
        start = time.monotonic()
        try:
            with self.assertRaises(RuntimeError):
                wait_for_children(children)
            self.assertLess(time.monotonic()-start, 10)
            self.assertTrue(all(not child.is_alive() for child in children))
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                child.join(timeout=5)

    def test_disabled_config_does_not_require_raft(self):
        validate_config({'mapping': {}})

    def test_prebirth_iterations_rejected_before_creating_workers(self):
        for value in (-1, 1.5, True, float('nan'), 'invalid'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_flow4d_refinement({'prebirth_pose_iterations': value})
        validate_flow4d_refinement({'prebirth_pose_iterations': 15})

    def test_existing_archive_rejected_without_touching_files(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory, 'cfg.yaml')
            marker.write_text('previous run')
            cfg = {'mapping': {'u2d': {'enable': True}}}
            with self.assertRaises(FileExistsError):
                validate_output(cfg, directory)
            self.assertEqual(marker.read_text(), 'previous run')
            validate_output({'mapping': {}}, directory)

    def test_enabled_config_rejects_frontend_feedback_and_missing_weights(self):
        cfg = {'mapping': {'enable': True, 'u2d': {'enable': True, 'raft_weights': '/missing'}},
               'tracking': {'frontend': {'enable_loop': False, 'enable_online_ba': False},
                            'backend': {'final_ba': False},
                            'uncertainty_params': {'activate': True, 'enable_affine_transform': True}}}
        with self.assertRaises(FileNotFoundError):
            validate_config(cfg)
        cfg['tracking']['uncertainty_params']['source'] = 'gaussian'
        with self.assertRaises(ValueError):
            validate_config(cfg)


if __name__ == '__main__':
    unittest.main()
