"""The RGB-D prior experiment must preserve units, holes and original defaults."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch


class SensorDepthPriorTests(unittest.TestCase):
    def test_mapping_rectification_override_does_not_change_frontend_configuration(self):
        import numpy as np
        from src.utils.datasets import BaseDataset,get_dataset
        cfg={'dataset':'fixture','tracking':{'depth_prior':'learned'}}
        class Reader:
            def __init__(self,cfg,device):
                self.rectify_depth_for_sensor=cfg['tracking']['depth_prior']=='sensor'
                self.fx_orig=self.fy_orig=2.;self.cx_orig=self.cy_orig=2.
                self.distortion=np.array([1.,0.,0.,0.,0.])
        raw=np.arange(1,26,dtype=np.uint16).reshape(5,5)
        with patch.dict('src.utils.datasets.dataset_dict',{'fixture':Reader}):
            frontend=get_dataset(cfg,'cpu')
            mapping=get_dataset(cfg,'cpu',rectify_depth=True)
        with patch('src.utils.datasets.cv2.imread',return_value=raw):
            a=BaseDataset.depthloader(frontend,0,['depth.png'],1.)
            b=BaseDataset.depthloader(mapping,0,['depth.png'],1.)
        self.assertEqual(a[2,4],15.)
        self.assertEqual(b[2,4],0.)
        self.assertEqual(cfg['tracking']['depth_prior'],'learned')
        self.assertFalse(frontend.rectify_depth_for_sensor)

    def test_preflight_requires_metric_ba_and_refuses_native_mapper_and_reused_output(self):
        from src.flow_droid.mapping.u2d_runtime import validate_config,validate_output
        config = {'tracking': {'depth_prior': 'sensor','backend': {'metric_depth_reg': True}},
                  'mapping': {'enable': False}}
        validate_config(config)
        config['tracking']['backend']['metric_depth_reg'] = False
        with self.assertRaises(ValueError):
            validate_config(config)
        config['tracking']['backend']['metric_depth_reg'] = True
        config['mapping']['enable'] = True
        with self.assertRaises(ValueError):
            validate_config(config)
        config['mapping']['enable'] = False
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'cfg.yaml').write_text('retained evidence')
            with self.assertRaises(FileExistsError):
                validate_output(config,directory)

    def test_sensor_branch_honors_depth_cache_request(self):
        import numpy as np
        from src.motion_filter import MotionFilter
        motion = object.__new__(MotionFilter)
        with tempfile.TemporaryDirectory() as directory:
            motion.cfg = {'tracking': {'depth_prior': 'sensor'},
                          'mono_prior': {'save_depth': True},'mapping': {'enable': False},
                          'data': {'output': directory}, 'scene': 'scene'}
            motion.device = 'cpu'
            motion.depth_prior(7, torch.ones(1, 3, 2, 3), torch.ones(2, 3)*2)
            cached = np.load(Path(directory)/'scene/mono_priors/depths/00007.npy')
        np.testing.assert_array_equal(cached,np.ones((2,3))*2)

    def test_dataset_rectifies_registered_depth_only_in_sensor_mode(self):
        import numpy as np
        from src.utils.datasets import BaseDataset
        reader = object.__new__(BaseDataset)
        reader.fx_orig = reader.fy_orig = 2.
        reader.cx_orig = reader.cy_orig = 2.
        reader.distortion = np.array([1., 0., 0., 0., 0.])
        raw = np.arange(1, 26, dtype=np.uint16).reshape(5, 5)
        with patch('src.utils.datasets.cv2.imread', return_value=raw):
            reader.rectify_depth_for_sensor = False
            original = reader.depthloader(0, ['depth.png'], 1.)
            self.assertEqual(original[2, 4], 15.)
            reader.rectify_depth_for_sensor = True
            rectified = reader.depthloader(0, ['depth.png'], 1.)
        self.assertEqual(rectified[2, 2], 13.)
        self.assertEqual(rectified[2, 4], 0.)
        self.assertEqual(rectified[2, 0], 0.)
        self.assertTrue(np.isin(rectified, np.append(raw.ravel(), 0)).all())

    def test_sensor_prior_keeps_meters_and_invalid_pixels_unconstrained(self):
        from src.flow_droid.tracking.depth_prior import sensor_depth_prior
        depth = torch.tensor([[2., 0., float('nan')], [-1., float('inf'), 3.]])
        result = sensor_depth_prior(depth, (2, 3), 'cpu')
        torch.testing.assert_close(result, torch.tensor([[2., 0., 0.], [0., 0., 3.]]))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isnan(depth[0, 2]))

    def test_sensor_prior_rejects_missing_or_misaligned_observations(self):
        from src.flow_droid.tracking.depth_prior import sensor_depth_prior
        for depth in (None, torch.ones(3, 2), torch.ones(1, 2, 3)):
            with self.assertRaises(ValueError):
                sensor_depth_prior(depth, (2, 3), 'cpu')

    def test_sensor_branch_bypasses_metric_depth_prediction(self):
        from src.motion_filter import MotionFilter
        motion = object.__new__(MotionFilter)
        motion.cfg = {'tracking': {'depth_prior': 'sensor'}}
        motion.device = 'cpu'
        with patch('src.motion_filter.predict_metric_depth', side_effect=AssertionError('must not predict')):
            result = motion.depth_prior(0, torch.ones(1, 3, 2, 3), torch.ones(2, 3)*2)
        torch.testing.assert_close(result, torch.ones(2, 3)*2)

    def test_default_branch_keeps_original_depth_predictor(self):
        from src.motion_filter import MotionFilter
        motion = object.__new__(MotionFilter)
        motion.cfg = {'tracking': {}, 'mono_prior': {'save_depth': False}, 'mapping': {'enable': False}}
        motion.device, motion.metric_depth_estimator = 'cpu', object()
        with patch('src.motion_filter.predict_metric_depth', return_value=torch.ones(2, 3)*4) as predict:
            result = motion.depth_prior(0, torch.ones(1, 3, 2, 3), torch.ones(2, 3)*2)
        self.assertEqual(float(result.mean()), 4.)
        predict.assert_called_once()

