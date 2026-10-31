import unittest
import json
from pathlib import Path

import yaml

from src import config
from src.flow_droid.mapping.temporal import validate_fourier_profile
from src.flow_droid.mapping.u2d_runtime import validate_config


SUITE = Path('configs/flow_droid/suite_full')
SCENES = (
    'bonn_balloon2', 'bonn_person_tracking', 'bonn_person_tracking2',
    'bonn_placing_nonobstructing_box', 'bonn_placing_nonobstructing_box2',
    'bonn_placing_nonobstructing_box3', 'bonn_synchronous', 'bonn_synchronous2',
    'freiburg3_sitting_rpy', 'freiburg3_sitting_static', 'freiburg3_sitting_xyz',
    'freiburg3_walking_rpy', 'freiburg3_walking_static', 'freiburg3_walking_xyz',
)
EXPERIMENT = Path('configs/flow_droid/temporal_pose_20261031')


class SuiteTemporalDefaultsTest(unittest.TestCase):
    def test_every_default_config_loads_gmm_with_unchanged_refinement(self):
        paths = [SUITE / 'base.yaml', SUITE / 'bonn_balloon.yaml']
        paths += [SUITE / f'{scene}.yaml' for scene in SCENES]
        paths += [SUITE / 'resolved' / f'{scene}.yaml' for scene in SCENES]
        for path in paths:
            with self.subTest(path=str(path)):
                cfg = config.load_config(str(path))
                options = cfg['mapping']['flow4d']
                self.assertIs(options.get('screen_radius_pruning'), False)
                self.assertEqual(options['temporal_model'], 'gmm')
                self.assertEqual(options['fourier_profile'], 'legacy')
                self.assertEqual(validate_fourier_profile(options), 'legacy')
                self.assertEqual(options['refine_iterations'], 4500)
                self.assertEqual(options['refine_isotropic_weight'], 0.0)
                self.assertEqual(options.get('pose_window', 0), 0)
                self.assertEqual(options.get('prebirth_pose_iterations', 0), 0)
                self.assertFalse(options.get('defer_refinement', False))
                validate_config(cfg)

    def test_frozen_record_describes_archive_result_and_profile(self):
        lock = json.loads(Path('docs/experiments/restored-gmm-20261031.lock.json').read_text())
        self.assertEqual(lock['result_kind'], 'offline_fixed_final_archive')
        self.assertEqual((lock['frame_count'], lock['training_nodes'], lock['nontraining_frames']), (358, 196, 162))
        self.assertEqual(lock['profile'], 'configs/flow_droid/restored_gmm_20261031/bonn_synchronous2.yaml')
        self.assertIs(lock['screen_radius_pruning'], False)
        self.assertEqual(lock['result']['dynamic_gaussians'], 8051)
        for artifact in lock['artifacts'].values():
            self.assertEqual(len(artifact['sha256']), 64)

    def test_suite_base_and_resolved_declare_screen_pruning_off(self):
        paths = [SUITE / 'base.yaml'] + [SUITE / 'resolved' / f'{scene}.yaml' for scene in SCENES]
        for path in paths:
            with self.subTest(path=str(path)):
                options = yaml.safe_load(path.read_text())['mapping']['flow4d']
                self.assertIs(options.get('screen_radius_pruning'), False)

    def test_relative_pose_historical_arms_explicitly_keep_screen_pruning(self):
        directory = Path('configs/flow_droid/gmm_relative_pose_20261031')
        for arm in ('pose0', 'pose15_legacy', 'pose15_relative'):
            path = directory / f'{arm}.yaml'
            declared = yaml.safe_load(path.read_text())['mapping']['flow4d']
            self.assertIs(declared.get('screen_radius_pruning'), True)
            self.assertIs(config.load_config(str(path))['mapping']['flow4d']['screen_radius_pruning'], True)

    def test_restored_profile_matches_screen_off_archive_options(self):
        candidate = config.load_config('configs/flow_droid/screen_pruning_20261031/candidate.yaml')
        restored = config.load_config('configs/flow_droid/restored_gmm_20261031/bonn_synchronous2.yaml')
        self.assertEqual(restored['mapping']['flow4d'], candidate['mapping']['flow4d'])
        self.assertIs(restored['save_gt_poses'], False)
        validate_config(restored)

    def test_comparison_arms_keep_explicit_temporal_profiles(self):
        for model, profile in (('gmm', 'legacy'), ('fourier', 'faithful')):
            for iterations in (0, 15):
                path = EXPERIMENT / f'{model}_pose{iterations}.yaml'
                with self.subTest(path=str(path)):
                    declared = yaml.safe_load(path.read_text())['mapping']['flow4d']
                    self.assertIs(declared.get('screen_radius_pruning'), True)
                    self.assertEqual(declared['temporal_model'], model)
                    self.assertEqual(declared['fourier_profile'], profile)
                    if model == 'fourier':
                        self.assertEqual(declared['fourier_order'], 4)
                        self.assertEqual(declared['fourier_opacity_bias'], 2.0)
                    cfg = config.load_config(str(path))
                    options = cfg['mapping']['flow4d']
                    self.assertEqual(validate_fourier_profile(options), profile)
                    self.assertEqual(options['prebirth_pose_iterations'], iterations)
                    self.assertEqual(options['refine_iterations'], 4500)
                    validate_config(cfg)


if __name__ == '__main__':
    unittest.main()
