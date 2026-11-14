import importlib.util
from pathlib import Path
import unittest


class DynamicResumeTests(unittest.TestCase):
    def test_completed_sequences_are_not_launched_again(self):
        source = Path(__file__).with_name('resume_dynamic_tum.py')
        self.assertTrue(source.is_file(), 'dynamic resume implementation missing')
        spec = importlib.util.spec_from_file_location('resume_dynamic_tum', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        completed = {('flow4dgs', 'walking_xyz'), ('flow4dgs', 'walking_static'),
                     ('flow4dgs', 'walking_rpy')}
        plan = module.pending_plan(completed)
        self.assertEqual(len(plan), 9)
        self.assertEqual(plan[0], ('flow4dgs', 'sitting_static'))
        self.assertEqual(len(plan), len(set(plan)))
        self.assertTrue(completed.isdisjoint(plan))


if __name__ == '__main__':
    unittest.main()
