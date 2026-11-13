import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.flow_droid.mapping.mask_source import configure_mask_source, external_static_mask


class MaskSourceTests(unittest.TestCase):
    def test_yolo_mask_complement_preserves_detected_people(self):
        with tempfile.TemporaryDirectory() as directory:
            dynamic = np.array([[True, False], [False, True]], dtype=bool)
            np.savez_compressed(Path(directory) / '12.npz', dynamic=dynamic)
            static = external_static_mask('yolo', 12, (2, 2), directory)
            np.testing.assert_array_equal(static, ~dynamic)
            with self.assertRaises(FileNotFoundError):
                external_static_mask('yolo', 13, (2, 2), directory)
            with self.assertRaises(ValueError):
                external_static_mask('yolo', 12, (3, 2), directory)

    def test_nonboolean_cache_is_rejected_instead_of_silently_thresholded(self):
        with tempfile.TemporaryDirectory() as directory:
            np.savez_compressed(Path(directory) / '1.npz', dynamic=np.ones((2, 2)))
            with self.assertRaises(ValueError):
                external_static_mask('yolo', 1, (2, 2), directory)

    def test_no_mask_assigns_every_observation_to_static(self):
        static = external_static_mask('none', 7, (2, 3), None)
        np.testing.assert_array_equal(static, np.ones((2, 3), dtype=bool))

    def test_external_policy_cannot_refresh_into_uncertainty_evidence(self):
        for source in ('yolo', 'none'):
            options = dict(mask_source=source, mask_cache='cache', nonrigid_evidence=True,
                           temporal_motion_support=True, bidirectional_score=True)
            configure_mask_source(options)
            self.assertFalse(options['nonrigid_evidence'])
            self.assertFalse(options['temporal_motion_support'])
            self.assertFalse(options['bidirectional_score'])
            self.assertTrue(options['flow_validity_masking'])

    def test_support_arm_cannot_silently_become_uncertainty_only(self):
        options = dict(mask_source='u_support')
        configure_mask_source(options)
        self.assertTrue(options['nonrigid_evidence'])
        self.assertTrue(options['temporal_motion_support'])
        self.assertTrue(options['flow_validity_masking'])

    def test_invalid_source_or_missing_semantic_cache_fails_early(self):
        for options in ({'mask_source': 'typo'}, {'mask_source': 'yolo'}):
            with self.assertRaises(ValueError):
                configure_mask_source(options)


if __name__ == '__main__':
    unittest.main()
