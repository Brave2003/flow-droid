import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MonoRetryTests(unittest.TestCase):
    def test_failed_process_retries_without_repeating_success(self):
        source = Path(__file__).with_name('monogs_retry.py')
        self.assertTrue(source.is_file(), 'retry implementation missing')
        spec = importlib.util.spec_from_file_location('monogs_retry', source)
        retry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(retry)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            counter = root / 'attempts'
            code = ("from pathlib import Path; import sys; p=Path(sys.argv[1]); "
                    "n=int(p.read_text())+1 if p.exists() else 1; "
                    "p.write_text(str(n)); sys.exit(0 if n==2 else 7)")

            def attempt(number):
                with (root / f'attempt-{number}.log').open('x') as log:
                    rc = subprocess.run([sys.executable, '-c', code, str(counter)],
                                        stdout=log, stderr=subprocess.STDOUT).returncode
                return {'success': rc == 0, 'returncode': rc}

            result, number = retry.run_attempts(attempt, max_attempts=3)
            self.assertTrue(result['success'])
            self.assertEqual(number, 2)
            self.assertEqual(counter.read_text(), '2')
            self.assertTrue((root / 'attempt-1.log').is_file())
            self.assertTrue((root / 'attempt-2.log').is_file())
            self.assertFalse((root / 'attempt-3.log').exists())


if __name__ == '__main__':
    unittest.main()
