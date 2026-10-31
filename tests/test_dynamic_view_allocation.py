import math
import random
import unittest
import torch
from src.flow_droid.mapping.dynamic_view_allocation import direction_stats, pair_score, select_views

class DynamicViewAllocationTests(unittest.TestCase):
 def setUp(self):
  self.h=self.w=16;self.depth=torch.ones(self.h,self.w,dtype=torch.float64)
  self.mask=torch.ones(self.h,self.w,dtype=torch.bool)
  self.flow=torch.zeros(self.h,self.w,2,dtype=torch.float64)
 def score(self,pred=None,obs=None,rev=None,src=None,dst=None,mask=None):
  return direction_stats(self.flow if pred is None else pred,self.flow if obs is None else obs,self.flow if rev is None else rev,self.depth if src is None else src,self.depth if dst is None else dst,self.mask if mask is None else mask)
 def test_score_is_pixel_norm_clipped_and_detached(self):
  pred=torch.zeros_like(self.flow,requires_grad=True);pred.data[...,0]=3*2/self.w;pred.data[...,1]=4*2/self.h
  s,n,total=self.score(pred=pred);self.assertAlmostEqual(s.item()/n.item(),5.0);self.assertEqual(n.item(),196);self.assertEqual(total.item(),256);self.assertFalse(s.requires_grad)
  pred.data[...,0]=30*2/self.w;pred.data[...,1]=0;s,n,_=self.score(pred=pred);self.assertEqual(s.item()/n.item(),20.)
 def test_reverse_warp_positive_translation_and_fb(self):
  f=self.flow.clone();b=self.flow.clone();f[...,0]=2/self.w;b[...,0]=-2/self.w
  s,n,total=self.score(obs=f,rev=b);self.assertEqual(n.item(),182);self.assertEqual(total.item(),256)
  b[...,0]=2/self.w;s,n,total=self.score(obs=f,rev=b);self.assertEqual(n.item(),0)
 def test_depth_strict_continuity_each_frame_without_cross_depth_equality(self):
  src=self.depth.clone();dst=self.depth.clone()*2
  s,n,_=self.score(src=src,dst=dst);self.assertEqual(n.item(),196)
  src[8,9]=src[8,8]+(.03+.03*src[8,8]);s,n,_=self.score(src=src,dst=dst);self.assertLess(n.item(),196)
  src[3,3]=float('nan');dst[5,5]=0;s,n,_=self.score(src=src,dst=dst);self.assertTrue(torch.isfinite(s));self.assertLess(n.item(),190)
 def test_bidirectional_minimum_support_and_ratio(self):
  d=torch.device('cpu');v=lambda x:torch.tensor(float(x),device=d)
  self.assertTrue(math.isnan(pair_score((v(630),v(63),v(100)),(v(640),v(64),v(100))).item()))
  self.assertTrue(math.isnan(pair_score((v(640),v(64),v(641)),(v(640),v(64),v(100))).item()))
  self.assertEqual(pair_score((v(640),v(64),v(640)),(v(1280),v(64),v(100))).item(),15.)
 def test_select_one_scored_slot_only_if_strictly_better(self):
  base=[10,9,8];all_views=[10,9,8,7,6]
  scores={9:1.,8:4.,7:7.,6:7.};prev={i:True for i in all_views};cache={6,7,8,9}
  self.assertEqual(select_views(base,all_views,scores,prev,cache),[10,6,8])
  scores[6]=scores[7]=1.;self.assertEqual(select_views(base,all_views,scores,prev,cache),base)
  scores={7:9.};self.assertEqual(select_views(base,all_views,scores,prev,cache),base)
  self.assertEqual(select_views([10,9],all_views,{9:1.,7:9.},prev,cache),[10,9])
 def test_pair_class_cache_and_duplicates_always_preserved(self):
  base=[10,9,8];all_views=[10,9,8,7,6];scores={9:1.,8:2.,7:5.,6:4.};prev={10:True,9:True,8:True,7:False,6:True}
  self.assertEqual(select_views(base,all_views,scores,prev,{7}),base)
  self.assertEqual(select_views(base,all_views,scores,prev,{6,7}),[10,6,8])
  self.assertEqual(select_views(base,all_views,scores,prev,set()),base)

 def test_missing_pair_class_key_and_all_nan_history_fall_back(self):
  from src.flow_droid.mapping.dynamic_view_allocation import CausalPriority
  base=[10,9,8];available=[10,9,8,7]
  self.assertEqual(select_views(base,available,{9:1.,7:5.},{9:True},{7}),base)
  priority=CausalPriority()
  priority.observe(25,9,torch.tensor(float('nan')))
  self.assertEqual(priority.select(34,base,available,{uid:True for uid in available},{7}),base)

class CausalPriorityTests(unittest.TestCase):
 def test_scores_are_frozen_only_from_steps_25_to_33_and_reset_per_node(self):
  from src.flow_droid.mapping.dynamic_view_allocation import CausalPriority
  s=CausalPriority();t=lambda v:torch.tensor(v,dtype=torch.float32)
  s.observe(24,7,t(100.));s.observe(25,9,t(1.));s.observe(33,7,t(7.));s.observe(34,6,t(100.))
  base=[10,9,8];available=[10,9,8,7,6];prev={i:True for i in available};cache={7,6}
  self.assertEqual(s.select(33,base,available,prev,cache),base)
  self.assertEqual(s.select(34,base,available,prev,cache),[10,7,8])
  s.observe(33,6,t(200.));self.assertEqual(s.select(35,base,available,prev,cache),[10,7,8])
  self.assertEqual(CausalPriority().select(34,base,available,prev,cache),base)
  self.assertEqual(s.select(50,base,available,prev,cache),base)
 def test_invalid_scores_cannot_replace_or_remove_baseline(self):
  from src.flow_droid.mapping.dynamic_view_allocation import CausalPriority
  s=CausalPriority();s.observe(25,9,torch.tensor(float('nan')));s.observe(25,7,torch.tensor(5.))
  a=[10,9,8,7];prev={i:True for i in a};self.assertEqual(s.select(34,[10,9,8],a,prev,{7}),[10,9,8])

class MappingWindowIntegrationTests(unittest.TestCase):
 def test_window_indices_keep_newest_count_and_match_pair_cache(self):
  from src.flow_droid.mapping.dynamic_view_allocation import CausalPriority, choose_window_indices
  priority=CausalPriority();priority.observe(25,9,torch.tensor(1.));priority.observe(25,7,torch.tensor(7.))
  window=[10,9,8,7];prev={10:9,9:8,8:7,7:6};cache={(7,6)};base=[0,1,2]
  self.assertEqual(choose_window_indices(priority,34,window,base,prev,cache),[0,3,2])
  self.assertEqual(choose_window_indices(priority,34,window,base,prev,set()),base)
  self.assertEqual(window,[10,9,8,7]);self.assertEqual(base,[0,1,2])
 def test_disabled_or_static_stage_never_changes_selection(self):
  from src.flow_droid.mapping.dynamic_view_allocation import CausalPriority, choose_window_indices
  p=CausalPriority();p.observe(25,9,torch.tensor(1.));p.observe(25,7,torch.tensor(7.))
  window=[10,9,8,7];prev={10:9,9:8,8:7,7:6};cache={(7,6)};base=[0,1,2]
  self.assertEqual(choose_window_indices(None,34,window,base,prev,cache),base)
  self.assertEqual(choose_window_indices(p,33,window,base,prev,cache),base)


class ActualMappingLoopTests(unittest.TestCase):
 def test_real_map_loop_reallocates_one_slot_without_extra_flow_or_steps(self):
  from types import SimpleNamespace
  from unittest import mock
  from tests.fused_mapping_fixture import _mapping_fixture,_fake_render
  from src.flow_droid.mapping.reference import mapping
  def run(enabled):
   m=_mapping_fixture(with_fourier=False);m.options.update(view_limit=3,history_views=1,dynamic_view_priority=enabled)
   m.config['Training'].update(flow_loss=1.,window_size=4);m.flow_ds=1;m.work_stats=None
   m.sparse_flow_active=lambda iteration: iteration % 4 != 0; m.sparse_flow_loss=lambda view: m.gaussians.value*0; m.gaussians.kf_list=[2,5,7,9,11];m.viewpoints={i:SimpleNamespace(uid=i,original_image=torch.zeros(3,16,16),depth=torch.ones(16,16).numpy(),motion_mask=torch.zeros(16,16,dtype=torch.bool),generate_flow=lambda *a,**k:(torch.zeros(16,16,2),torch.zeros(16,16,2))) for i in m.gaussians.kf_list}
   m.flow_cache={(5,2):None,(7,5):None,(9,7):None,(11,9):None};m.output=None
   trace=[];m.record_optimization=lambda iteration,window,history:trace.append((list(window),list(history)))
   count=[]; rgb_count=[]
   def rgb(*a,**kw):
    rgb_count.append(1)
    return _fake_render(*a,**kw)
   def flow(*a,**kw):
    count.append((kw['viewpoint_camera1'].uid,kw['viewpoint_camera2'].uid))
    return {'render':m.gaussians.value*0+torch.ones(3,16,16)*kw['viewpoint_camera1'].uid*.01}
   torch.manual_seed(43);random.seed(43)
   with mock.patch.object(mapping,'render',rgb),mock.patch.object(mapping,'render_flow',flow),mock.patch.object(mapping,'get_loss_mapping',lambda cfg,img,*a,**kw:img.sum()*0):
    m.map([11,9,7,5],iters=50,dynamic_network='offset')
   return trace,count,len(rgb_count),torch.random.get_rng_state(),random.getstate()
  baseline,bc,br,bs,bp=run(False);candidate,cc,cr,cs,cp=run(True)
  self.assertEqual(len(baseline),50);self.assertEqual(len(candidate),50);self.assertEqual(len(bc),len(cc))
  self.assertEqual(br,cr);self.assertTrue(torch.equal(bs,cs));self.assertEqual(bp,cp)
  self.assertEqual(baseline[:34],candidate[:34]);self.assertTrue(any(a[0]!=b[0] for a,b in zip(baseline[34:],candidate[34:])))
  for (a,ah),(b,bh) in zip(baseline,candidate):
   self.assertEqual(len(a),len(b));self.assertEqual(a[0],b[0]);self.assertEqual(ah,bh);self.assertLessEqual(len(set(a)-set(b)),1)

