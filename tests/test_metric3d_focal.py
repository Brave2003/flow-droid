"""Metric3D de-canonicalization uses the actual input camera intrinsics."""
import copy
import inspect
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


class ConstantCanonicalModel:
    def __init__(self,value=1.):
        self.value=value
        self.calls=0
        self.shape=None
    def inference(self,data):
        x=data['input'];self.calls+=1;self.shape=tuple(x.shape)
        return torch.full((1,1,x.shape[-2],x.shape[-1]),self.value,dtype=x.dtype,device=x.device),None,None


class Metric3DFocalTests(unittest.TestCase):
    def test_bonn_and_equivalent_resized_input_use_model_space_focal(self):
        from src.utils.mono_priors import metric_depth_estimators as estimators
        self.assertIn('input_fx',inspect.signature(estimators._predict_metric3d_depth).parameters)
        cfg={'cam':{'fx':542.822841}};before=copy.deepcopy(cfg)
        for h,w,fx in ((384,512,434.2582728),(480,640,542.822841)):
            with self.subTest(shape=(h,w)):
                model=ConstantCanonicalModel()
                output=estimators._predict_metric3d_depth(model,torch.zeros(1,3,h,w),cfg,'cpu',input_fx=fx)
                self.assertEqual(model.shape,(1,3,616,1064))
                self.assertEqual(tuple(output.shape),(h,w))
                torch.testing.assert_close(output,torch.full((h,w),.69662264595),atol=2e-6,rtol=0)
        self.assertEqual(cfg,before)

    def test_crop_and_both_resize_bounds_use_supplied_focal(self):
        from src.utils.mono_priors import metric_depth_estimators as estimators
        self.assertIn('input_fx',inspect.signature(estimators._predict_metric3d_depth).parameters)
        # Cropping the 384x512 stream to 360x480 does not change fx.
        cases=((360,480,434.2582728,434.2582728*(616/360)/1000),
               (320,1000,600.,600.*(1064/1000)/1000))
        for h,w,fx,want in cases:
            with self.subTest(shape=(h,w)):
                model=ConstantCanonicalModel()
                output=estimators._predict_metric3d_depth(model,torch.zeros(1,3,h,w),
                    {'cam':{'fx':999.}},'cpu',input_fx=fx)
                self.assertEqual(model.shape,(1,3,616,1064))
                torch.testing.assert_close(output,torch.full((h,w),want),atol=2e-6,rtol=0)

    def test_metric3d_invalid_focal_rejects_before_inference(self):
        from src.utils.mono_priors import metric_depth_estimators as estimators
        self.assertIn('input_fx',inspect.signature(estimators.predict_metric_depth).parameters)
        for fx in (None,0.,-1.,float('nan'),float('inf'),'invalid',torch.ones(2)):
            with self.subTest(fx=fx):
                model=ConstantCanonicalModel()
                with self.assertRaisesRegex(ValueError,'input_fx'):
                    estimators.predict_metric_depth(model,0,torch.zeros(1,3,16,16),
                        {'mono_prior':{'depth':'metric3d_vit_large'}},'cpu',save_depth=False,input_fx=fx)
                self.assertEqual(model.calls,0)

    def test_first_and_later_accepted_keyframes_forward_stream_intrinsics(self):
        from src import motion_filter
        self.assertIn('intrinsics',inspect.signature(motion_filter.MotionFilter.depth_prior).parameters)
        class Video:
            def __init__(self):
                self.counter=SimpleNamespace(value=0);self.down_scale=8;self.timestamp=torch.tensor([0.,0.])
                self.stored=[]
            def append(self,*args):
                self.stored.append(args[5].clone());self.counter.value+=1
        model=motion_filter.MotionFilter.__new__(motion_filter.MotionFilter)
        model.cfg={'tracking':{'force_keyframe_every_n_frames':1},
                   'mono_prior':{'save_depth':False},'mapping':{'enable':False,'uncertainty_params':{'activate':False}}}
        model.device='cpu';model.video=Video();model.MEAN=torch.zeros(3,1,1);model.STDV=torch.ones(3,1,1)
        model.uncertainty_aware=False;model.metric_depth_estimator=object();model.thresh=.1;model.count=0
        model._MotionFilter__feature_encoder=lambda inputs:torch.zeros(1,1,1)
        model._MotionFilter__context_encoder=lambda inputs:(torch.zeros(1,1,1),torch.zeros(1,1,1))
        model.update=lambda *args:(None,torch.ones(1,1,1,2),None)
        seen=[]
        def predict(*args,**kwargs):
            fx=kwargs.get('input_fx')
            seen.append(None if fx is None else float(fx))
            return torch.ones(16,16)
        image=torch.ones(1,3,16,16)
        first=torch.tensor([434.,435.,252.,190.]);later=torch.tensor([410.,411.,240.,180.])
        with patch.object(motion_filter.lietorch.SE3,'Identity',return_value=SimpleNamespace(data=torch.zeros(1,7))), \
             patch.object(motion_filter,'CorrBlock',return_value=lambda coords:torch.zeros(1)), \
             patch.object(motion_filter,'predict_metric_depth',side_effect=predict):
            model.track(0,image,first)
            model.track(1,image,later)
        self.assertEqual(seen,[434.,410.])
        torch.testing.assert_close(model.video.stored[0],first/8)
        torch.testing.assert_close(model.video.stored[1],later/8)

    def test_sensor_prior_still_needs_no_intrinsics(self):
        from src.motion_filter import MotionFilter
        model=MotionFilter.__new__(MotionFilter)
        model.cfg={'tracking':{'depth_prior':'sensor'}};model.device='cpu'
        result=model.depth_prior(0,torch.ones(1,3,2,3),torch.ones(2,3)*2)
        torch.testing.assert_close(result,torch.ones(2,3)*2)


if __name__=='__main__':
    unittest.main()
