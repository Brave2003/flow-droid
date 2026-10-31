import unittest
from unittest.mock import patch
import json
import tempfile
from pathlib import Path

import torch


class FusedReliabilityTests(unittest.TestCase):
    def test_hybrid_uses_reliable_measurement_and_finite_fallback(self):
        from src.motion_filter import MotionFilter
        motion = object.__new__(MotionFilter)
        motion.cfg = {'tracking': {'depth_prior': 'hybrid', 'sensor_depth_filter': 'edges'},
                      'mono_prior': {'save_depth': False}, 'mapping': {'enable': False}}
        motion.device, motion.metric_depth_estimator = 'cpu', object()
        sensor = torch.ones(5, 5) * 2
        sensor[0, 0] = 0
        learned = torch.ones(5, 5) * 4
        learned[0, 0] = float('nan')
        learned[0, 1] = float('inf')
        with patch('src.motion_filter.predict_metric_depth', return_value=learned) as predict:
            result = motion.depth_prior(3, torch.ones(1, 3, 5, 5), sensor, intrinsics=[256.])
        self.assertEqual(float(result[3, 3]), 2.)
        self.assertEqual(float(result[0, 0]), 0.)
        self.assertEqual(float(result[0, 1]), 0.)
        self.assertEqual(float(result[1, 1]), 4.)
        self.assertTrue(bool((torch.isfinite(result) & (result >= 0)).all()))
        self.assertEqual(predict.call_args.kwargs['input_fx'], 256.)

    def test_common_union_and_frame_count(self):
        from scripts.evaluate_full_sequence import common_nontraining
        result = common_nontraining(439, [[0, 1], [1, 3], [5], [8]])
        self.assertEqual(len(result), 434)
        self.assertNotIn(3, result)
        with self.assertRaises(ValueError):
            common_nontraining(438, [[]])
        with self.assertRaises(ValueError):
            common_nontraining(439, [[439]])

    def test_full_rgb_psnr_does_not_use_rgbd_mask(self):
        from src.flow_droid.mapping.photometric import masked_psnr
        target = torch.ones(3, 2, 2)
        target[:, 0, 0] = 0
        image = target.clone()
        image[:, 0, 0] = 1
        valid_depth = torch.ones(2, 2, dtype=torch.bool)
        valid_depth[0, 0] = False
        mask = (target > 0) & valid_depth[None]
        self.assertAlmostEqual(masked_psnr(image, target, mask), 120.)
        self.assertAlmostEqual(masked_psnr(image, target), 6.0206, places=4)

    def test_eight_reports_use_union_and_reject_duplicate_frames(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from summarize_fused_sequence import summarize
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(8):
                frame = index // 2
                value = [0., 1., 2., 5.][frame]
                record = {'training_frame_ids': [frame],
                          'mean_all439': {'psnr_observed': value, 'depth_l1_expected': value},
                          'frames': [{'frame_id': i, 'psnr_observed': float(i) + value,
                                      'depth_l1_expected': float(i) + value} for i in range(439)]}
                path = Path(directory) / f'{index}.json'
                path.write_text(json.dumps(record))
                paths.append(path)
            result = summarize(paths)
            self.assertEqual(result['common_count'], 435)
            self.assertEqual(result['common_frame_ids'][0], 4)
            self.assertEqual(result['interaction']['pre']['all439']['psnr_observed'], 2.)
            self.assertEqual(result['interaction']['post']['common_nontraining']['depth_l1_expected'], 2.)
            record['frames'][-1]['frame_id'] = 0
            paths[-1].write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                summarize(paths)
