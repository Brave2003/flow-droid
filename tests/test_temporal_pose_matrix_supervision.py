"""Real CPU sessions + simulated GPU admission; never query or expose CUDA.

Set MATRIX_RUNNER_SCRIPT to the pinned original or unapplied candidate script.
Nested helpers are executed from their exact AST, with only external GPU/git
queries substituted. All subprocesses are Python CPU fixtures in fresh sessions.
"""
import ast
import importlib.util
import inspect
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest


HERE = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get('MATRIX_RUNNER_SCRIPT', HERE/'scripts/run_temporal_pose_matrix.py')).resolve()
TMP_PARENT = Path(os.environ.get('MATRIX_TEST_TMPDIR', tempfile.gettempdir()))
spec = importlib.util.spec_from_file_location('matrix_candidate_under_test', TARGET)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
tree = ast.parse(TARGET.read_text())
main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


class FastEvent(threading.Event):
    def wait(self, timeout=None):
        return super().wait(min(timeout, .01) if timeout is not None else timeout)


class Harness:
    def __init__(self, folder, free=20000):
        self.path = Path(folder)
        self.children = []
        self.stop = FastEvent()
        self.ns = dict(vars(runner))
        self.ns.update(ROOT=self.path, output=self.path,
            plan={'source_commit': 'sealed', 'source_hashes': {}},
            git=lambda *args: 'sealed', source_hashes=lambda: {},
            state={'status': 'running', 'jobs': {}}, guard=threading.RLock(),
            slots={2: threading.Semaphore(2), 3: threading.Semaphore(2)},
            admission_lock=threading.Lock(),
            starts={2: threading.Lock(), 3: threading.Lock()}, last_start={2: 0., 3: 0.},
            stop=self.stop, processes={}, free_memory=lambda gpu: free,
            time=types.SimpleNamespace(monotonic=lambda: time.monotonic()*100,
                                       sleep=lambda seconds: time.sleep(min(seconds, .01))),
            subprocess=types.SimpleNamespace(Popen=self.spawn, STDOUT=subprocess.STDOUT,
                TimeoutExpired=subprocess.TimeoutExpired,
                check_output=self.gpu_query))
        selected = {'save_state', 'check_source', 'cleanup_one', 'cleanup', 'run_stage', 'worker', 'batch'}
        nodes = [node for node in ast.walk(main)
                 if isinstance(node, ast.FunctionDef) and node.name in selected]
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                     str(TARGET), 'exec'), self.ns)

    def gpu_query(self, command, **kwargs):
        if command[0] != 'nvidia-smi':
            raise AssertionError('unexpected external command')
        return ''  # Simulated empty NVML process sample; no GPU query executes.

    def spawn(self, command, **kwargs):
        if command[0] != sys.executable or '-c' not in command:
            raise AssertionError('CPU fixture commands only')
        kwargs['env'] = dict(kwargs.get('env', os.environ), CUDA_VISIBLE_DEVICES='')
        child = subprocess.Popen(command, **kwargs)
        self.children.append(child)
        return child

    def command(self, code, *args):
        return [sys.executable, '-B', '-c', code, *map(str, args)]

    def training_command(self, code, *args):
        return self.command(code, *args, 'run.py', '--output',
                            self.path/('training_'+str(time.monotonic_ns())))

    def own(self, gpu, *, released=False, training=True):
        child = self.spawn(self.command('import time; time.sleep(60)'), start_new_session=True)
        name = 'existing_'+str(child.pid)
        self.ns['processes'][name] = child
        self.ns['state']['jobs'][name] = {'status': 'running', 'gpu': gpu, 'pid': child.pid,
                                         'training': training, 'initialization_released': released}
        return child

    def close(self):
        self.stop.set()
        for child in self.children:
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait(timeout=3)


class MatrixSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TMP_PARENT)
        self.h = Harness(self.tmp.name)

    def tearDown(self):
        self.h.close()
        self.tmp.cleanup()

    def blocked(self, gpu, free, owned):
        self.h.ns['free_memory'] = lambda card: free if card == gpu else 0
        for _ in range(owned): self.h.own(gpu)
        timer = threading.Timer(.12, self.h.stop.set)
        timer.start()
        try:
            try: self.h.ns['worker']('incoming', gpu, self.h.training_command('pass'))
            except RuntimeError: pass
        finally:
            timer.cancel()
        self.assertNotIn('pid', self.h.ns['state']['jobs'].get('incoming', {}),
                         'inadmissible stage was actually spawned')

    def test_gpu2_training_refuses_below_18000_mib(self):
        self.blocked(2, 17999, 0)

    def test_gpu3_training_refuses_below_18000_mib(self):
        self.blocked(3, 17999, 0)

    def test_gpu3_refuses_second_owned_group_even_with_free_memory(self):
        self.blocked(3, 22000, 1)

    def test_gpu2_refuses_third_owned_group(self):
        self.blocked(2, 22000, 2)

    def test_gpu2_admits_second_group_at_threshold(self):
        self.h.own(2, released=True)
        self.h.ns['free_memory'] = lambda ignored: 18000
        self.h.ns['worker']('incoming', 2, self.h.training_command('pass'))
        self.assertEqual(self.h.ns['state']['jobs']['incoming']['status'], 'complete')

    def test_gpu3_admits_first_group_at_threshold(self):
        self.h.ns['free_memory'] = lambda ignored: 18000
        self.h.ns['worker']('incoming', 3, self.h.training_command('pass'))
        self.assertEqual(self.h.ns['state']['jobs']['incoming']['status'], 'complete')

    def test_training_falls_back_from_blocked_gpu3_to_gpu2(self):
        self.h.ns['free_memory'] = lambda card: {2: 18000, 3: 14280}[card]
        self.h.ns['worker']('fallback', 3, self.h.training_command('pass'))
        entry = self.h.ns['state']['jobs']['fallback']
        self.assertEqual(entry['gpu'], 2)
        self.assertEqual(entry['preferred_gpu'], 3)

    def test_second_same_card_initialization_waits_for_real_tracking_done_log(self):
        self.h.ns['free_memory'] = lambda card: 24000 if card == 2 else 0
        released, started = self.h.path/'released.txt', self.h.path/'started.txt'
        first = ('import time,sys,pathlib; time.sleep(.8); '
                 'pathlib.Path(sys.argv[1]).write_text(str(time.monotonic())); '
                 'print("Tracking Done!", flush=True); time.sleep(.4)')
        second = 'import time,sys,pathlib; pathlib.Path(sys.argv[1]).write_text(str(time.monotonic()))'
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.h.ns['worker'], 'initializing', 2,
                                 self.h.training_command(first, released))
            deadline = time.monotonic()+2
            while 'pid' not in self.h.ns['state']['jobs'].get('initializing', {}):
                if time.monotonic()>deadline:
                    self.fail('first CPU fixture did not start')
                time.sleep(.005)
            self.h.ns['worker']('waiting', 2, self.h.training_command(second, started))
            future.result()
        self.assertGreaterEqual(float(started.read_text()), float(released.read_text()))
        self.assertEqual(self.h.ns['state']['jobs']['waiting']['gpu'], 2)

    def test_evaluation_allows_second_gpu3_job_at_lower_threshold(self):
        self.h.own(3, training=False)
        self.h.ns['free_memory'] = lambda card: 9500 if card == 3 else 0
        timer = threading.Timer(.2, self.h.stop.set)
        timer.start()
        try:
            try:
                self.h.ns['worker']('evaluation', 3, self.h.command('pass'))
            except RuntimeError as error:
                self.fail('lower-memory evaluation was incorrectly blocked: '+str(error))
        finally:
            timer.cancel()
        self.assertEqual(self.h.ns['state']['jobs']['evaluation']['status'], 'complete')

    def test_failed_full_group_preserves_independent_success(self):
        done = self.h.path/'success.txt'
        entries = [('bad', 2, self.h.command('import time; time.sleep(.05); raise SystemExit(2)')),
                   ('good', 3, self.h.command('import pathlib,sys,time; time.sleep(.2); pathlib.Path(sys.argv[1]).write_text("done")', done))]
        kwargs = {'independent': True} if 'independent' in inspect.signature(self.h.ns['batch']).parameters else {}
        failure = None
        try: failures = self.h.ns['batch'](entries, **kwargs)
        except RuntimeError as error: failure = error
        self.assertTrue(done.exists(), f'independent valid group was cancelled: {failure}')
        self.assertEqual(self.h.ns['state']['jobs']['good']['status'], 'complete')
        self.assertIn('bad', failures)
        self.assertFalse(self.h.stop.is_set())
        self.assertFalse(self.h.ns['processes'])

    def test_child_artifact_reaps_hung_parent_without_touching_other_group(self):
        for name in ('tracking_child_error.txt', 'mapping_child_error.txt'):
            with self.subTest(name=name):
                other = self.h.own(3)
                target = self.h.path/name.replace('.txt', '')
                scene = target/'bonn_synchronous2'
                code = ('from pathlib import Path; import sys,time; '
                        'p=Path(sys.argv[3])/"bonn_synchronous2"; p.mkdir(parents=True); '
                        f'(p/{name!r}).write_text("CUDA OOM fixture"); time.sleep(60)')
                with self.assertRaises(Exception) as caught:
                    self.h.ns['worker'](name, 2, self.h.command(code, 'run.py', '--output', target), timeout=30)
                self.assertIn('child error', str(caught.exception))
                entry = self.h.ns['state']['jobs'][name]
                self.assertEqual(entry['status'], 'failed')
                self.assertFalse(live(entry['pid']))
                self.assertTrue(live(other.pid))
                self.assertFalse(self.h.stop.is_set())

    def test_traceback_reaps_hung_parent(self):
        code = 'import time; print("Traceback (most recent call last):", flush=True); time.sleep(60)'
        with self.assertRaises(Exception) as caught:
            self.h.ns['worker']('traceback', 2, self.h.command(code), timeout=30)
        self.assertIn('traceback', str(caught.exception))
        self.assertFalse(live(self.h.ns['state']['jobs']['traceback']['pid']))

    def test_zero_exit_with_traceback_is_not_marked_complete(self):
        with self.assertRaises(RuntimeError):
            self.h.ns['worker']('false_success', 2,
                self.h.command('print("Traceback (most recent call last):", flush=True)'))
        self.assertEqual(self.h.ns['state']['jobs']['false_success']['status'], 'failed')

    def test_dead_leader_failure_reaps_surviving_child_group(self):
        child_pid = self.h.path/'orphan.pid'
        code = ('import subprocess,sys,pathlib; '
                'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
                'pathlib.Path(sys.argv[1]).write_text(str(p.pid)); raise SystemExit(2)')
        with self.assertRaises(RuntimeError):
            self.h.ns['worker']('leader_exits', 2, self.h.command(code, child_pid))
        self.assertFalse(live(int(child_pid.read_text())), 'failed leader left a live child')
        self.assertNotIn('leader_exits', self.h.ns['processes'])

    def test_smoke_failure_still_cancels_owned_groups(self):
        other = self.h.own(3)
        with self.assertRaises(RuntimeError):
            self.h.ns['batch']([('smoke_bad', 2, self.h.command('raise SystemExit(2)'))])
        self.assertTrue(self.h.stop.is_set())
        self.assertFalse(live(other.pid))

    def test_source_pin_change_remains_fatal_in_independent_batch(self):
        other = self.h.own(3)
        self.h.ns['git'] = lambda *args: 'changed'
        kwargs = {'independent': True} if 'independent' in inspect.signature(self.h.ns['batch']).parameters else {}
        with self.assertRaises(RuntimeError):
            self.h.ns['batch']([('source_changed', 2, self.h.command('pass'))], **kwargs)
        self.assertTrue(self.h.stop.is_set())
        self.assertFalse(live(other.pid))

    def test_source_hash_changes_after_start_cancel_all_independent_groups(self):
        source = self.h.path/'mock_source.py'
        source.write_text('sealed source')
        self.h.ns['source_hashes'] = lambda: {'mock_source.py': source.read_text()}
        self.h.ns['plan']['source_hashes'] = self.h.ns['source_hashes']()
        other = self.h.own(3, training=False)
        markers = [self.h.path/'first.started', self.h.path/'second.started']
        code = ('import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text("running"); '
                'time.sleep(60)')
        entries = [(name, gpu, self.h.command(code, marker), 100)
                   for name, gpu, marker in zip(('first', 'second'), (2, 3), markers)]
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(self.h.ns['batch'], entries, independent=True)
            deadline = time.monotonic()+2
            while not all(marker.exists() for marker in markers):
                if time.monotonic()>deadline:
                    self.fail('both real CPU fixtures must start before the source changes')
                time.sleep(.005)
            self.assertTrue(all(live(self.h.ns['state']['jobs'][name]['pid'])
                                for name in ('first', 'second')))
            source.write_text('changed after both Popen calls')
            with self.assertRaises(runner.SourceChanged):
                result.result(timeout=3)
        self.assertTrue(self.h.stop.is_set())
        self.assertFalse(live(other.pid))
        self.assertFalse(self.h.ns['processes'])
        self.assertTrue(all(not live(self.h.ns['state']['jobs'][name]['pid'])
                            for name in ('first', 'second')))

    def test_head_changes_after_fast_gradient_exit_cannot_complete_stage(self):
        source = self.h.path/'mock_head.txt'
        source.write_text('sealed')
        self.h.ns['git'] = lambda *args: source.read_text()
        other = self.h.own(2, training=False)
        original_spawn = self.h.spawn
        def completed_fixture(command, **kwargs):
            process = original_spawn(command, **kwargs)
            process.wait(timeout=2)
            source.write_text('changed after the final subprocess exited')
            return process
        self.h.ns['subprocess'].Popen = completed_fixture
        name = 'smoke_fourier_native_gradient'
        with self.assertRaises(runner.SourceChanged):
            self.h.ns['batch']([(name, 3, self.h.command('pass'))])
        self.assertTrue(self.h.stop.is_set())
        self.assertEqual(self.h.ns['state']['jobs'][name]['status'], 'failed')
        self.assertFalse(live(other.pid))
        self.assertFalse(self.h.ns['processes'])

    def test_missing_reference_blocks_common_eval_but_keeps_successful_own_eval(self):
        node = next(node for node in ast.walk(main) if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == 'arm'
                    and isinstance(node.iter, ast.Name) and node.iter.id == 'ARMS')
        ns = dict(self.h.ns, ARMS=('gmm_pose0', 'fourier_pose0'),
                  full_failures={'gmm_pose0': 'OOM'}, evaluations=[], reference=self.h.path/'full/gmm_pose0/bonn_synchronous2')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(TARGET), 'exec'), ns)
        self.assertEqual([entry[0] for entry in ns['evaluations']], ['fourier_pose0_eval_own'])
        blocked = ns['state']['jobs'].get('fourier_pose0_eval_common', {})
        self.assertEqual(blocked.get('status'), 'blocked')


if __name__ == '__main__':
    unittest.main(verbosity=2)
