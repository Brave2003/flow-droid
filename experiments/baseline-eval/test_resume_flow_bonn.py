import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('resume_flow_bonn', Path(__file__).with_name('resume_flow_bonn.py'))
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


class FlowBonnResumeTests(unittest.TestCase):
    def test_completed_scenes_are_not_scheduled(self):
        pending = resume.pending_sequences({'balloon', 'balloon2'})
        self.assertEqual(len(pending), 7)
        self.assertNotIn('balloon', pending)
        self.assertNotIn('balloon2', pending)

    def test_share_only_with_known_single_bonn_job_and_headroom(self):
        active = [{'gpu': 1, 'method': '4dgs', 'pid': 100, 'smoke': False}]
        self.assertTrue(resume.can_launch(1, 24500, [101, 102], active, [], 'running',
                                          lambda pid, parent: parent == 100))
        self.assertFalse(resume.can_launch(0, 30000, [], [], [], 'blocked', lambda *_: False))
        self.assertFalse(resume.can_launch(1, 20000, [101], active, [], 'running', lambda *_: True))
        self.assertFalse(resume.can_launch(1, 24500, [101, 102], active, [], 'running',
                                           lambda pid, parent: pid == 101))
        self.assertFalse(resume.can_launch(1, 30000, [], [], [], 'running', lambda *_: False))
        self.assertTrue(resume.can_launch(2, 30000, [], [], [], 'blocked', lambda *_: False))
        self.assertFalse(resume.can_launch(1, 30000, [], active, [1], 'running', lambda *_: True))

    def test_gpu0_requires_explicit_opt_in_and_exclusive_ownership(self):
        self.assertFalse(resume.can_launch(0, 30000, [], [], [], 'running', lambda *_: False))
        self.assertTrue(resume.can_launch(0, 30000, [], [], [], 'running', lambda *_: False, include_gpu0=True))
        self.assertFalse(resume.can_launch(0, 30000, [123], [], [], 'running', lambda *_: False, include_gpu0=True))
        self.assertFalse(resume.can_launch(0, 30000, [], [], [0], 'running', lambda *_: False, include_gpu0=True))

    def test_resume_partition_rejects_duplicate_or_missing_jobs(self):
        completed = [{'sequence': 'balloon'}, {'sequence': 'balloon2'}]
        active = [{'sequence': 'person_tracking'}]
        pending = [s for s in resume.SCENES if s not in {'balloon', 'balloon2', 'person_tracking'}]
        resume.validate_resume_partition(completed, active, pending, [])
        with self.assertRaises(ValueError):
            resume.validate_resume_partition(completed, active, pending + ['balloon'], [])
        with self.assertRaises(ValueError):
            resume.validate_resume_partition(completed, active, pending[1:], [])

    def test_parent_must_be_paused_or_explicitly_retired(self):
        with self.assertRaises(ValueError):
            resume.queue_parent_state(os.getpid(), allow_retired=True)
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            os.kill(child.pid, signal.SIGSTOP)
            for _ in range(100):
                if (Path('/proc') / str(child.pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0] == 'T':
                    break
                time.sleep(.01)
            self.assertEqual(resume.queue_parent_state(child.pid, allow_retired=False), 'paused')
        finally:
            os.kill(child.pid, signal.SIGCONT)
            child.terminate()
            child.wait()
        with self.assertRaises(ValueError):
            resume.queue_parent_state(child.pid, allow_retired=False)
        self.assertEqual(resume.queue_parent_state(child.pid, allow_retired=True), 'retired')

    def test_resolve_main_queue_follows_valid_handover_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old, new = base / 'old', base / 'new'
            old.mkdir()
            new.mkdir()
            (new / 'state.json').write_text(json.dumps({'status': 'running'}))
            (old / 'state.json').write_text(json.dumps({'status': 'handed_off', 'handoff_state': str(new / 'state.json')}))
            root, state = resume.resolve_main_queue(old, base)
            self.assertEqual(root, new)
            self.assertEqual(state['status'], 'running')
            (old / 'state.json').write_text(json.dumps({'status': 'handed_off', 'handoff_state': '/etc/passwd'}))
            with self.assertRaises(ValueError):
                resume.resolve_main_queue(old, base)

    def test_retired_queue_adopts_only_the_matching_runner_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', str(resume.RUNNER),
                                      '--sequence', 'placing_nonobstructing_box2', '--gpu', '2',
                                      '--output-root', str(root / 'runs')])
            try:
                item = {'pid': child.pid, 'sequence': 'placing_nonobstructing_box2', 'gpu': 2}
                self.assertTrue(resume.matches_retired_runner(item, root))
                self.assertFalse(resume.matches_retired_runner({**item, 'gpu': 1}, root))
                self.assertFalse(resume.matches_retired_runner({**item, 'sequence': 'synchronous'}, root))
            finally:
                child.terminate()
                child.wait()


if __name__ == '__main__':
    unittest.main()
