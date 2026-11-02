"""CPU contracts for the accepted single-arm full-input batch."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from scripts import run_accepted_bonn_tum as runner
except ImportError:
    runner = None


class AcceptedBatchTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(runner, 'accepted full-input runner is missing')
        self.r = runner

    def resident(self, count=332, kind='train', memory=13000, budget=18000):
        return dict(frame_count=count, task_class='short' if count<=400 else 'long',
                    kind=kind, current_owned_mib=memory, budget_mib=budget, gpu_uuid='GPU-test')

    def test_count_boundary_and_full_render_command(self):
        self.assertEqual([self.r.task_class(n) for n in (399,400,401)], ['short','short','long'])
        for bad in (0,-1,True,400.0,None):
            with self.assertRaises(ValueError): self.r.task_class(bad)
        cmd = self.r.stage_command(Path('/fresh'), 'freiburg2_xyz', 'own_source', Path('/own'))
        self.assertEqual(cmd[-2:], ['--device','cuda:0'])
        self.assertNotIn('--frame-ids',cmd)
        self.assertNotIn('--max-frames',cmd)
        self.assertIn('/own/run/freiburg2_xyz',cmd)

    def test_long_exclusive_in_both_directions_including_render(self):
        for kind in ('train','eval'):
            self.assertFalse(self.r.admission(1,401,kind,[self.resident()],99999,'GPU-test')['allowed'])
            self.assertFalse(self.r.admission(1,400,kind,[self.resident(401)],99999,'GPU-test')['allowed'])
            self.assertTrue(self.r.admission(1,401,kind,[],99999,'GPU-test')['allowed'])

    def test_future_growth_is_reserved_at_inclusive_boundary(self):
        a = self.r.admission(1,332,'eval',[self.resident()],11000,'GPU-test')
        self.assertTrue(a['allowed']); self.assertEqual(a['required_free_mib'],11000)
        self.assertFalse(self.r.admission(1,332,'eval',[self.resident()],10999,'GPU-test')['allowed'])
        self.assertFalse(self.r.admission(1,332,'eval',[self.resident(memory=1500)],22000,'GPU-test')['allowed'])

    def test_short_pair_ceiling_and_unknown_residents(self):
        self.assertFalse(self.r.admission(0,332,'train',[],99999,'GPU-test')['allowed'])
        self.assertFalse(self.r.admission(1,332,'train',[self.resident()],99999,'GPU-test')['allowed'])
        self.assertFalse(self.r.admission(1,332,'eval',[self.resident(),self.resident(kind='eval')],99999,'GPU-test')['allowed'])
        for key, value in [('frame_count',None),('task_class',None),('current_owned_mib',None),('budget_mib',None),('gpu_uuid','GPU-other')]:
            row=self.resident(); row[key]=value
            self.assertFalse(self.r.admission(1,332,'eval',[row],99999,'GPU-test')['allowed'],key)
        self.assertFalse(self.r.admission(1,332,'eval',[],None,'GPU-test')['allowed'])

    def test_resource_policy_keeps_comparators_and_caps_without_truncation(self):
        self.assertEqual(self.r.capacity('bonn_placing_nonobstructing_box2',677),350)
        self.assertEqual(self.r.capacity('bonn_balloon',439),455)
        self.assertEqual(self.r.capacity('freiburg2_xyz',3669),1024)
        cfg=self.r.config_validation('freiburg2_xyz')
        self.assertEqual((cfg['max_frames'],cfg['stride']),(-1,1))
        rec=self.r.resource_record('freiburg2_xyz',cfg)
        self.assertGreater(rec['slot_gpu_bytes'], 0)
        self.assertGreater(rec['train_budget_mib'],18000)

    def test_all_native_inventory_identities_and_camera_families(self):
        self.assertEqual(len(self.r.SCENES),22)
        self.assertEqual(sum(s['count'] for s in self.r.SCENES.values()),20647)
        for scene in self.r.SCENES:
            cfg=self.r.config_validation(scene)
            self.assertEqual(cfg['scene'],scene)
            self.assertTrue(Path(cfg['data']['input_folder']).is_absolute())
        fr1=self.r.config_validation('freiburg1_desk')['cam']
        fr2=self.r.config_validation('freiburg2_xyz')['cam']
        self.assertEqual((fr1['fx'],fr1['fy'],fr1['cx'],fr1['cy']),(517.3,516.5,318.6,255.3))
        self.assertEqual(fr2['distortion'],[0.2312,-0.7849,-0.0033,-0.0001,0.9172])
        self.assertEqual((fr1['H_edge'],fr1['W_edge'],fr1['png_depth_scale']),(8,8,5000))

    def test_effective_config_rejects_policy_and_family_drift(self):
        cfg=self.r.config_validation('freiburg1_desk')
        for section,key,value in [('cam','fx',535.4),('tracking','buffer',350),('mapping','enable',False)]:
            bad=copy.deepcopy(cfg);bad[section][key]=value
            with self.assertRaises(ValueError): self.r.validate_config(bad,'freiburg1_desk')
        bad=copy.deepcopy(cfg);bad['tracking']['localization_experiments']['flow_init']=True
        with self.assertRaises(ValueError): self.r.validate_config(bad,'freiburg1_desk')

    def test_original_comparator_effective_configs_match(self):
        from src.config import load_config
        for scene in self.r.COMPARATORS:
            original=load_config(str(ROOT/f'configs/flow_droid/accepted_20261102/{scene}.yaml'))
            actual=self.r.config_validation(scene)
            original['tracking']['localization_experiments']['flow_init']=False
            original['mapping']['flow4d']['causal_pose_iterations']=0
            for c in (original,actual):
                c.pop('inherit_from',None);c['data'].pop('output',None)
            self.assertEqual(actual,original)

    def test_only_exact_new_paths_are_allowed_over_gated_source(self):
        pin=dict(files={'src/core.py':'old'},native={},weights={},python='python')
        current=copy.deepcopy(pin);current['files']['scripts/run_accepted_bonn_tum.py']='new'
        self.r.compare_gated_source(current,pin)
        for key in ('src/core.py','configs/unreviewed.yaml'):
            bad=copy.deepcopy(current);bad['files'][key]='bad'
            with self.assertRaises(RuntimeError):self.r.compare_gated_source(bad,pin)

    def test_input_hash_mutation_even_with_restored_stat_is_rejected(self):
        import os
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'rgb.png';p.write_bytes(b'abc');st=p.stat()
            seal={'scene':{'files':{str(p):dict(size=3,mtime_ns=st.st_mtime_ns,sha256=self.r.digest(p))}}}
            p.write_bytes(b'xyz');os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
            self.r.verify_inputs(seal)
            with self.assertRaises(RuntimeError): self.r.verify_inputs(seal,full=True)

    def test_all_historical_live_attempts_charge_once_and_block_relaunch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for n in (1,2):
                p=root/f'jobs/bonn_synchronous/train/attempt-{n:03d}';p.mkdir(parents=True)
                self.r.write_json(p/'job.json',dict(gpu=1,gpu_uuid='GPU-test',kind='train',frame_count=332,task_class='short',budget_mib=18000))
                self.r.write_json(p/'launch.json',dict(supervisor_pid=n,supervisor_start=str(n),pgid=n,gpu=1))
                self.r.write_json(p/'worker_state.json',dict(supervisor_pid=n,supervisor_start=str(n),pgid=n,gpu=1,gpu_uuid='GPU-test',kind='train'))
            with mock.patch.object(self.r.worker_tools,'attempt_status',return_value='orphaned'), mock.patch.object(self.r.worker_tools,'gpu_memory_used',return_value=500):
                owned=self.r.live_owned(root)
                self.assertEqual(len(owned[1]),2)
                _,status=self.r.status_for(root,'bonn_synchronous','train')
                self.assertEqual(status,'orphaned')
                self.assertFalse(self.r.launchable(status,True))

    def test_failure_missing_actual_rc_and_late_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);self.r.write_json(p/'worker_state.json',dict(status='complete',returncode=0))
            self.assertEqual(self.r.worker_tools.attempt_status(p),'interrupted')
            (p/'worker.rc').write_text('23\n')
            self.assertEqual(self.r.worker_tools.attempt_status(p),'failed')
            (p/'worker.rc').write_text('0\n');(p/'worker.log').write_text('Traceback (most recent call last)')
            self.assertFalse(self.r.stage_valid(p,'bonn_synchronous','train'))
            self.assertTrue(self.r.launchable('failed',True));self.assertFalse(self.r.launchable('failed',False))

    def test_own_render_requires_latest_valid_training_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'jobs/bonn_synchronous/train/attempt-001';p.mkdir(parents=True)
            with mock.patch.object(self.r,'stage_valid',return_value=True), mock.patch.object(self.r.worker_tools,'attempt_status',return_value='complete'):
                self.r.require_own_run(root,'bonn_synchronous',p/'run/bonn_synchronous')
                with self.assertRaises(ValueError):self.r.require_own_run(root,'bonn_synchronous',root/'other')
            with mock.patch.object(self.r.worker_tools,'attempt_status',return_value='failed'):
                with self.assertRaises(ValueError): self.r.require_own_run(root,'bonn_synchronous',p/'run/bonn_synchronous')

    def test_closed_worker_matches_original_supervisor_start_identity(self):
        launch=dict(supervisor_pid=123,supervisor_start='original-start',pgid=123,gpu=2)
        state=dict(launch,worker_pid=124,worker_start='child-start')
        self.r.validate_launch_identity(launch,state)
        changed=dict(state,supervisor_start='recycled-pid')
        with self.assertRaises(ValueError):self.r.validate_launch_identity(launch,changed)
        with self.assertRaises(ValueError):self.r.validate_launch_identity({},state)

    def test_metrics_empty_and_failed_support_remain_unavailable(self):
        self.assertEqual(self.r.metric_scope([],[])['status'],'unavailable')
        row={'frame_id':0,**{k:1. for k in self.r.evaluation.METRICS}}
        row['lpips_raw']=None
        result=self.r.metric_scope([row],[0])
        self.assertEqual(result['status'],'unavailable');self.assertIn('lpips_raw',result['reason'])
        self.assertEqual(result['frame_ids'],[0])

    def test_render_full_coverage_and_own_nodes_are_strict(self):
        rows=[{'frame_id':i,'training':i==1,**{k:float(i+1) for k in self.r.evaluation.METRICS}} for i in range(3)]
        payload=dict(pose_source='source',frame_count=3,evaluated_frame_ids=[0,1,2],training_frame_ids=[1],hashes={'own':'hash'},metric_masks=self.r.hybrid.RENDER_MASKS,lpips='alexnet, full image',frames=rows,
            mean_all={k:2. for k in self.r.evaluation.METRICS},mean_nontraining={k:2. for k in self.r.evaluation.METRICS})
        self.r.hybrid.validate_render_payload(payload,3,[1],{'own':'hash'})
        for key,value in [('evaluated_frame_ids',[0,1]),('hashes',{'other':'hash'}),('training_frame_ids',[2])]:
            bad=copy.deepcopy(payload);bad[key]=value
            with self.assertRaises(ValueError):self.r.hybrid.validate_render_payload(bad,3,[1],{'own':'hash'})

    def test_native_training_receipt_schemas_and_pruning_counters(self):
        source=[{'status':'warmup'},{'status':'tracked_local'},{'status':'tracked_local'}]
        metadata={'status':'complete','counts':{'warmup':1,'tracked_local':2}}
        self.r.validate_causal_metadata(metadata,source,3)
        bad=copy.deepcopy(metadata);bad['counts']['tracked_local']=1
        with self.assertRaises(ValueError):self.r.validate_causal_metadata(bad,source,3)
        manifest=dict(status='complete',mode='automatic final_refine, same online backend',iterations=4500,seed=43,
            training_frame_ids=[0,2],effective_options={'isotropic_weight':0.0})
        self.r.validate_final_manifest(manifest,[0,2])
        bad=copy.deepcopy(manifest);bad['effective_options']['isotropic_weight']=1.0
        with self.assertRaises(ValueError):self.r.validate_final_manifest(bad,[0,2])
        event=dict(screen_radius_pruning=False,screen_only_removed={'static':0,'dynamic':0},union_removed={'static':3,'dynamic':2})
        out=self.r.pruning_evidence([{'pruning_events':[event]}])
        self.assertEqual(out['screen_only_removed'],0);self.assertEqual(out['union_removed'],5)
        event['screen_only_removed']['dynamic']=1
        with self.assertRaises(ValueError):self.r.pruning_evidence([{'pruning_events':[event]}])

    def test_tensor_slot_estimate_matches_current_native_shapes(self):
        rec=self.r.resource_record('freiburg2_xyz',self.r.config_validation('freiburg2_xyz'))
        self.assertEqual(rec['slot_gpu_bytes'],8911930)
        self.assertEqual(rec['slot_cpu_bytes'],3852288)
        self.assertEqual(rec['admission_slot_gpu_bytes'],8936506)
        self.assertEqual(rec['train_budget_mib'],23745)

    def test_failed_collection_keeps_sequence_and_metric_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            self.r.write_json(root/'source_seal.json',{'runtime':{'head':'frozen'}})
            self.r.write_json(root/'input_seal.json',{})
            failed=root/'jobs/scene/train/attempt-001';failed.mkdir(parents=True)
            self.r.write_json(failed/'worker_state.json',dict(status='failed',returncode=23,failure_evidence='actual native rc23'))
            with mock.patch.object(self.r,'SCENES',{'scene':{'count':401}}), mock.patch.object(self.r,'verify_formal_seal'), mock.patch.object(self.r,'verify_inputs'), mock.patch.object(self.r,'live_owned',return_value={1:[],2:[],3:[]}), mock.patch.object(self.r,'status_for',return_value=(failed,'failed')):
                receipt=self.r.collect(root,require_complete=False)
            self.assertEqual(receipt['status'],'incomplete')
            result=self.r.read_json(root/'summary.json')['sequences']['scene']
            self.assertEqual(result['status'],'unavailable')
            self.assertEqual(result['stages']['train']['reason'],'actual native rc23')
            import csv
            with (root/'reconstruction.csv').open() as handle:
                rows=list(csv.DictReader(handle))
            self.assertEqual(len(rows),30)
            self.assertTrue(all(r['status']=='unavailable' and r['mean']=='' for r in rows))

    def test_successful_tracking_remains_reported_when_render_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);train=root/'jobs/scene/train/attempt-001';train.mkdir(parents=True)
            render=root/'jobs/scene/own_source/attempt-001';render.mkdir(parents=True)
            self.r.write_json(root/'source_seal.json',{'runtime':{'head':'frozen'}})
            self.r.write_json(root/'input_seal.json',{})
            evidence=dict(run=str(train/'run/scene'),training_frame_ids=[0],gaussians={'total':2,'dynamic':1,'static':1},global_iteration=4500,
                localization={'bootstrap':{'effective':True},'ba_weights':{'event_count':3,'conflict_positive_events':1}},pruning={'screen_only_removed':0})
            trajectory={'scopes':{name:{'matched':3,'ate':{'rmse_m':0.12},'rpe_fixed_time':{'pairs':[]}} for name in ('causal_source_own','causal_source_common_online_nt','source_filled_offline')}}
            def status(root,scene,stage): return (train,'complete') if stage=='train' else (render,'failed')
            with mock.patch.object(self.r,'SCENES',{'scene':{'count':3}}), mock.patch.object(self.r,'verify_formal_seal'), mock.patch.object(self.r,'verify_inputs'), mock.patch.object(self.r,'live_owned',return_value={1:[],2:[],3:[]}), mock.patch.object(self.r,'status_for',side_effect=status), mock.patch.object(self.r,'record_training_evidence',return_value=evidence), mock.patch.object(self.r.evaluation,'journals',return_value=([{'frame_id':i,'status':'tracked_local'} for i in range(3)],None)), mock.patch.object(self.r.evaluation,'trajectory',return_value=trajectory):
                receipt=self.r.collect(root,require_complete=False)
            result=self.r.read_json(root/'summary.json')['sequences']['scene']
            self.assertEqual(receipt['native_successful_stages'],1)
            self.assertEqual(result['trajectory']['scopes']['causal_online']['ate']['rmse_m'],0.12)
            self.assertEqual(result['reconstruction']['all']['status'],'unavailable')

    def test_render_extra_rows_cannot_hide_outside_declared_ids(self):
        rows=[{'frame_id':i,'training':i==1,**{k:2. for k in self.r.evaluation.METRICS}} for i in range(4)]
        payload=dict(pose_source='source',frame_count=3,evaluated_frame_ids=[0,1,2],training_frame_ids=[1],hashes={},
            metric_masks=self.r.hybrid.RENDER_MASKS,lpips='alexnet, full image',frames=rows,
            mean_all={k:2. for k in self.r.evaluation.METRICS},mean_nontraining={k:2. for k in self.r.evaluation.METRICS})
        with self.assertRaises(ValueError):self.r.validate_render_payload(payload,3,[1],{})

    def test_dry_run_is_read_only_and_uses_full_counts(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'absent'
            p=subprocess.run([sys.executable,str(ROOT/'scripts/run_accepted_bonn_tum.py'),'--root',str(root)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            report=json.loads(p.stdout);self.assertEqual(report['native_inputs'],20647)
            self.assertEqual(report['train_stages'],22);self.assertEqual(report['render_stages'],22)
            self.assertFalse(root.exists())


if __name__=='__main__': unittest.main()
