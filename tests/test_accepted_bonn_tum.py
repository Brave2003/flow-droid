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

    def training_fixture(self, folder):
        import numpy as np
        import torch
        import yaml
        attempt=Path(folder)/'attempt-001';run=attempt/'run/bonn_synchronous'
        (run/'flow4d').mkdir(parents=True);(run/'traj').mkdir()
        cfg=self.r.config_validation('bonn_synchronous');cfg['data']['output']=str(attempt/'run')
        (run/'cfg.yaml').write_text(yaml.safe_dump(cfg))
        table=np.column_stack([np.arange(332),np.zeros((332,6)),np.ones(332)])
        np.savetxt(run/'traj/est_poses_full.txt',table);np.savetxt(run/'gt_poses.txt',table)
        source=[dict(frame_id=i,status='tracked_local',c2w=np.eye(4).tolist(),references=[],tracking_seconds=0.01) for i in range(332)]
        (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in source))
        runtime=dict(head='reviewed-head',files={'src/runtime.py':'reviewed-hash','src/other.py':'other-reviewed-hash'})
        provenance=dict(source_commit='reviewed-head',source_hashes={'src/runtime.py':'reviewed-hash'})
        self.r.write_json(run/'causal_metadata.json',dict(provenance,status='complete',ground_truth_used=False,counts={'tracked_local':332}))
        final=copy.deepcopy(cfg['mapping']['flow4d']);final.update(isotropic_weight=0.,refine_seed=43,refine_iterations=4500)
        manifest=dict(provenance,status='complete',mode='automatic final_refine, same online backend',iterations=4500,seed=43,
            training_frame_ids=[0,1,2],online_options=copy.deepcopy(cfg['mapping']['flow4d']),effective_options=final)
        self.r.write_json(run/'flow4d/final_refine_manifest.json',manifest)
        (run/'flow4d/refinement.jsonl').write_text(''.join(json.dumps(dict(iteration=i,objective=1.,seconds=0.,gaussians=2,frame_ids=[0,1,2]))+'\n' for i in range(1,4501)))
        (run/'flow4d/mapping.jsonl').write_text(json.dumps(dict(iterations=1050,born=2,static_count=1,dynamic_count=1,seconds=.01))+'\n')
        (run/'localization_events.jsonl').write_text(json.dumps(dict(method='bootstrap_summary',enabled=True,updated=11,failed=0))+'\n')
        self.r.write_json(run/'flow4d/refinement_work.json',{})
        self.r.write_json(attempt/'worker_state.json',dict(status='complete',returncode=0))
        checkpoint=dict(provenance,nframes=332,refinement_completed=True,kf_list=[0,1,2],global_iteration=4500,
            state={'dygs':torch.tensor([True,False])},options=copy.deepcopy(final))
        model=run/'flow4d/flow4d_map.pt';torch.save(checkpoint,model)
        return attempt,model,checkpoint,manifest,cfg,runtime

    def test_consistent_native_checkpoint_payload_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            attempt,_,_,_,_,runtime=self.training_fixture(td)
            evidence=self.r.record_training_evidence(attempt,'bonn_synchronous',runtime)
            self.assertEqual(evidence['training_frame_ids'],[0,1,2])

    def test_foreign_or_inconsistent_checkpoint_cannot_acquire_training_evidence(self):
        import torch
        mutations=[('source_commit','foreign-head'),('source_hashes',{'src/runtime.py':'foreign-hash'}),
            ('source_hashes',{}),('source_hashes',{'src/other.py':'other-reviewed-hash'}),('source_commit',None),('options',{'temporal_model':'fourier','isotropic_weight':123.}),('options',None)]
        for key,value in mutations:
            with self.subTest(key=key,value=value), tempfile.TemporaryDirectory() as td:
                attempt,model,payload,_,_,runtime=self.training_fixture(td)
                payload[key]=value;payload['commit']='reviewed-head';torch.save(payload,model)
                with self.assertRaises(ValueError):self.r.record_training_evidence(attempt,'bonn_synchronous',runtime)
                self.assertFalse((attempt/'training_evidence.json').exists())

    def test_checkpoint_and_manifest_cannot_agree_on_unaccepted_options(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            attempt,model,payload,manifest,_,runtime=self.training_fixture(td)
            payload['options']['temporal_model']='fourier';manifest['effective_options']['temporal_model']='fourier'
            torch.save(payload,model);self.r.write_json(model.parent/'final_refine_manifest.json',manifest)
            with self.assertRaises(ValueError):self.r.record_training_evidence(attempt,'bonn_synchronous',runtime)

    def test_historical_peak_requires_same_scene_resource_stage_and_success(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.r.write_json(root/'source_seal.json',{})
            cfg=self.r.config_validation('bonn_synchronous');resource=self.r.resource_record('bonn_synchronous',cfg)
            def attempt(n,scene='bonn_synchronous',kind='train',res=resource,success=True):
                p=root/f'jobs/{scene}/{kind}/attempt-{n:03d}';p.mkdir(parents=True)
                self.r.write_json(p/'job.json',dict(scene=scene,kind=kind,stage='train' if kind=='train' else 'own_source',resource=res,frame_count=self.r.SCENES[scene]['count'],
                    source_seal_sha256=self.r.digest(root/'source_seal.json')))
                self.r.write_json(p/'worker_state.json',dict(kind=kind,peak_nvml_mib=23500,status='complete' if success else 'failed',returncode=0 if success else 23))
                (p/'worker.rc').write_text('0' if success else '23')
                return p
            attempt(1,scene='freiburg2_xyz',res=self.r.resource_record('freiburg2_xyz',self.r.config_validation('freiburg2_xyz')))
            attempt(2,success=False)
            attempt(3,res=dict(resource,buffer=1024))
            attempt(4,kind='eval')
            self.assertEqual(self.r.stage_budget('bonn_synchronous','train',root),18000)
            attempt(5)
            self.assertEqual(self.r.stage_budget('bonn_synchronous','train',root),24524)

    def test_physical_capacity_uses_driver_reserved_and_unknown_is_waiting(self):
        with mock.patch.object(self.r.subprocess,'check_output',return_value='24564, 354\n'):
            self.assertEqual(self.r.gpu_capacity(1),24210)
        with mock.patch.object(self.r.subprocess,'check_output',return_value='24564, N/A\n'):
            self.assertIsNone(self.r.gpu_capacity(1))
        self.assertEqual(self.r.budget_feasibility(24524,{1:24210,2:24210,3:24210})['status'],'unreachable')
        self.assertEqual(self.r.budget_feasibility(18000,{1:24210,2:24210,3:24210})['status'],'possible')
        self.assertEqual(self.r.budget_feasibility(24524,{1:24210,2:None,3:24210})['status'],'unknown')
        self.assertEqual(self.r.budget_feasibility(24210,{1:24210,2:24210,3:24210})['status'],'possible')

    def test_controller_waits_for_unknown_capacity_and_pressure_then_finishes_feasible(self):
        import io
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);scenes={s:self.r.SCENES[s] for s in ('bonn_synchronous','bonn_synchronous2')}
            self.r.write_json(root/'input_seal.json',{s:{'frame_count':v['count']} for s,v in scenes.items()})
            states={s:'pending' for s in scenes};started=[]
            def status(root,scene,stage): return (None,states[scene] if stage=='train' else 'pending')
            def start(base,job):started.append(job['scene']);states[job['scene']]='failed'
            with mock.patch.object(self.r,'SCENES',scenes), mock.patch.object(self.r.sys,'argv',['runner','--run','--expected-head','reviewed','--root',str(root)]), mock.patch.object(self.r.worker_tools,'source_seal',return_value={'head':'reviewed'}), mock.patch.object(self.r,'verify_base_source'), mock.patch.object(self.r,'native_gates'), mock.patch.object(self.r.hybrid,'evaluation_weight_seal',return_value={}), mock.patch.object(self.r,'verify_formal_seal'), mock.patch.object(self.r,'verify_inputs'), mock.patch.object(self.r,'live_owned',return_value={1:[],2:[],3:[]}), mock.patch.object(self.r,'status_for',side_effect=status), mock.patch.object(self.r,'stage_budget',side_effect=lambda scene,kind,root:24524 if scene=='bonn_synchronous' else 18000), mock.patch.object(self.r,'gpu_capacity',side_effect=[None]*3+[24210]*9), mock.patch.object(self.r.worker_tools,'gpu_uuid',return_value='GPU-test'), mock.patch.object(self.r.worker_tools,'gpu_free',side_effect=[17000,17000,17000,24208]), mock.patch.object(self.r.worker_tools,'start_job',side_effect=start), mock.patch.object(self.r,'collect',return_value={'status':'incomplete'}), mock.patch.object(self.r.time,'sleep',side_effect=[None,None,None,AssertionError('impossible work must not wait forever')]) as sleep, mock.patch('sys.stdout',new_callable=io.StringIO):
                with self.assertRaisesRegex(RuntimeError,'physical GPU capacity'):self.r.main()
            self.assertEqual(started,['bonn_synchronous2'])
            self.assertEqual(sleep.call_count,3)
            self.assertEqual(self.r.read_json(root/'admission_status.json')['stages']['bonn_synchronous/train']['status'],'unreachable')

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

    def test_unreachable_pending_stage_keeps_physical_reason_in_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.r.write_json(root/'source_seal.json',{'runtime':{'head':'reviewed'}})
            self.r.write_json(root/'input_seal.json',{})
            decision=dict(self.r.budget_feasibility(24524,{1:24210,2:24210,3:24210}),frame_count=332,task_class='short')
            self.r.write_json(root/'admission_status.json',dict(source_seal_sha256=self.r.digest(root/'source_seal.json'),stages={'scene/train':decision}))
            with mock.patch.object(self.r,'SCENES',{'scene':{'count':332}}), mock.patch.object(self.r,'verify_formal_seal'), mock.patch.object(self.r,'verify_inputs'), mock.patch.object(self.r,'live_owned',return_value={1:[],2:[],3:[]}), mock.patch.object(self.r,'status_for',return_value=(None,'pending')):
                receipt=self.r.collect(root,require_complete=False)
            result=self.r.read_json(root/'summary.json')['sequences']['scene']
            self.assertEqual(receipt['native_successful_stages'],0)
            self.assertEqual(result['stages']['train']['status'],'pending')
            self.assertEqual(result['stages']['train']['resource_admission']['budget_mib'],24524)
            self.assertIn('driver-reserved',result['stages']['train']['reason'])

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
