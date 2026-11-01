import importlib.util
import json
import os
import signal
import subprocess
import time
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controller = module('run_localization_four_matrix')
        cls.evaluation = module('evaluate_localization_matrix')

    def test_capacity_never_gpu0_and_one_training(self):
        r = self.controller
        self.assertFalse(r.can_admit(0, 'train', [], 50000, 10000, 3000))
        self.assertFalse(r.can_admit(1, 'train', ['train'], 50000, 10000, 3000))
        self.assertTrue(r.can_admit(1, 'eval', ['train'], 4000, 10000, 3000))
        self.assertFalse(r.can_admit(1, 'eval', ['train'], 2000, 10000, 3000))
        self.assertFalse(r.can_admit(1, 'eval', ['train','eval'], 50000, 10000, 3000))
        self.assertFalse(r.can_admit(1, 'eval', ['eval'], 50000, 10000, 3000))

    def test_worker_records_real_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            job = {'command':[sys.executable, '-c', 'import sys; sys.exit(23)'], 'gpu':1,
                   'attempt':str(d), 'kind':'train', 'sample_seconds':0.02}
            with mock.patch.object(self.controller, 'gpu_memory_used', return_value=None):
                self.controller.worker(job)
            self.assertEqual((d/'worker.rc').read_text().strip(), '23')
            status=json.loads((d/'worker_state.json').read_text())
            self.assertEqual(status['returncode'], 23)
            self.assertEqual(status['status'], 'failed')

    def test_running_identity_is_not_started_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            state={'status':'running','supervisor_pid':123,'supervisor_start':'7'}
            (p/'worker_state.json').write_text(json.dumps(state))
            with mock.patch.object(self.controller, 'same_process', return_value=True):
                self.assertEqual(self.controller.attempt_status(p), 'running')
                self.assertFalse(self.controller.should_launch(p, retry_failed=True))

    def test_rc_zero_without_complete_artifacts_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'worker.rc').write_text('0\n')
            (p/'worker_state.json').write_text('{"status":"complete","returncode":0}')
            self.assertEqual(self.controller.attempt_status(p, validator=lambda:False), 'invalid')

    def test_smoke_verification_requires_journal_refine_and_no_child_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp); (r/'traj').mkdir(); (r/'flow4d').mkdir()
            (r/'cfg.yaml').write_text('{}')
            trajectory=''.join(f'{i} 0 0 0 0 0 0 1\n' for i in range(3))
            (r/'traj/est_poses_full.txt').write_text(trajectory); (r/'gt_poses.txt').write_text(trajectory)
            (r/'causal_trajectory.jsonl').write_text(''.join(json.dumps({'frame_id':i,'status':'warmup'})+'\n' for i in range(3)))
            (r/'causal_metadata.json').write_text('{"status":"complete"}')
            (r/'flow4d/final_refine_manifest.json').write_text('{"status":"complete","iterations":20}')
            (r/'flow4d/flow4d_map.pt').write_bytes(b'map')
            self.assertTrue(self.controller.verify_run(r,3,20))
            self.assertFalse(self.controller.verify_run(r,3,4500))
            (r/'tracking_child_error.txt').write_text('failure')
            self.assertFalse(self.controller.verify_run(r,3,20))

    def test_fixed_time_pairs_and_union_not_adjacent_or_individual_nt(self):
        e=self.evaluation
        pairs=e.time_pairs([0.,.2,.6,1.,1.19,1.61], [0,1,2,3,4,5], 1., .03)
        self.assertEqual([(a,b) for a,b,_ in pairs],[(0,3),(1,4),(2,5)])
        self.assertEqual(e.common_nt(6, [[0,2],[1,2],[4]]), [3,5])

    def test_pose_report_accepts_reader_groundtruth_list(self):
        import numpy as np
        poses=[np.eye(4) for _ in range(4)]
        for p,xyz in zip(poses,[(0,0,0),(1,0,0),(1,1,0),(2,1,0)]): p[:3,3]=xyz
        result=self.evaluation.pose_report(range(4),poses,poses,[0.,1.,2.,3.])
        self.assertAlmostEqual(result['ate']['rmse_m'],0.)
        self.assertAlmostEqual(result['sim3_diagnostic']['scale'],1.)

    def test_stationary_trajectory_is_reportable_without_fitting_scale(self):
        import numpy as np
        gt=[np.eye(4) for _ in range(4)]
        est=[np.eye(4) for _ in range(4)]
        for pose in est: pose[:3,3]=[2.,-1.,.5]
        result=self.evaluation.pose_report(range(4),est,gt,[0.,1.,2.,3.])
        self.assertIsNone(result['sim3_diagnostic']['scale'])
        self.assertAlmostEqual(result['ate']['rmse_m'],0.)
        self.assertAlmostEqual(result['rpe_fixed_time']['translation_rmse_m'],0.)
        self.assertIn('reader native corrected GT',result['ground_truth_convention'])
        json.dumps(result,allow_nan=False)

    def test_pure_rotation_retains_se3_and_rpe_without_unobservable_sim3(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        gt=[np.eye(4) for _ in range(4)]
        est=[np.eye(4) for _ in range(4)]
        for i in range(4):
            gt[i][:3,:3]=Rotation.from_euler('z',i*8,degrees=True).as_matrix()
            est[i][:3,:3]=Rotation.from_euler('z',i*7,degrees=True).as_matrix()
        result=self.evaluation.pose_report(range(4),est,gt,[0.,1.,2.,3.])
        self.assertIsNone(result['sim3_diagnostic']['scale'])
        self.assertIn('unobservable',result['sim3_diagnostic']['status'])
        self.assertAlmostEqual(result['ate']['rmse_m'],0.)
        self.assertAlmostEqual(result['rpe_fixed_time']['rotation_rmse_deg'],1.,places=5)
        json.dumps(result,allow_nan=False)

    def test_node_source_and_active_are_distinct_and_node_only(self):
        import numpy as np
        gt=[np.eye(4) for _ in range(4)]
        for i,p in enumerate(gt): p[:3,3]=[(0,0,0),(1,0,0),(1,1,0),(2,1,0)][i]
        cameras={}
        for i in (0,1,2):
            source=np.linalg.inv(gt[i]); active=source.copy(); active[0,3]-=.2*i
            cameras[i]={'source_w2c':source,'w2c':active}
        result=self.evaluation.node_trajectories({'kf_list':[0,1,2],'cameras':cameras},gt,[0.,1.,2.,3.])
        self.assertEqual(result['frame_ids'],[0,1,2])
        self.assertAlmostEqual(result['source']['ate']['rmse_m'],0.)
        self.assertGreater(result['active']['ate']['rmse_m'],0.)

    def test_success_state_with_failure_evidence_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'worker.rc').write_text('0\n')
            (p/'worker_state.json').write_text(json.dumps({'status':'complete','returncode':0,'failure_evidence':'child error'}))
            self.assertNotEqual(self.controller.attempt_status(p,validator=lambda:True),'complete')

    def test_native_log_marker_is_failure_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'native.log').write_text('mapping_child_error: worker died')
            self.assertIn('mapping_child_error',self.controller.failure_evidence(p))

    def test_seal_checked_again_after_final_collection(self):
        with mock.patch.object(self.controller,'verify_seal',side_effect=[None,RuntimeError('changed during collection')]), \
             mock.patch.object(self.controller,'verify_input_stats'):
            callback=mock.Mock()
            with self.assertRaisesRegex(RuntimeError,'changed during collection'):
                self.controller.finish_if_complete(1,1,{}, {},callback)
            callback.assert_called_once()

    def test_seals_are_verified_before_final_collection(self):
        with mock.patch.object(self.controller,'verify_seal',side_effect=RuntimeError('changed')), \
             mock.patch.object(self.controller,'verify_input_stats') as verify_inputs:
            callback=mock.Mock()
            with self.assertRaisesRegex(RuntimeError,'changed'):
                self.controller.finish_if_complete(1,1,{}, {},callback)
            callback.assert_not_called()

    def test_child_traceback_cleans_own_session_without_faking_rc(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); code=("import subprocess,sys,time; "
                "subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                "print('Traceback (most recent call last)',flush=True); time.sleep(60)")
            job={'command':[sys.executable,'-c',code],'gpu':1,'attempt':str(p),'kind':'train',
                 'sample_seconds':.05,'monitor_group':True,'cleanup_grace_seconds':.2}
            (p/'job.json').write_text(json.dumps(job))
            proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_localization_four_matrix.py'),
                                   '--worker-json',str(p/'job.json')],start_new_session=True,
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGKILL); proc.wait()
            state=json.loads((p/'worker_state.json').read_text())
            self.assertEqual(state['status'],'failed')
            self.assertIn('Traceback',state['failure_evidence'])
            self.assertEqual(int((p/'worker.rc').read_text()),state['returncode'])
            self.assertFalse(self.controller.group_alive(proc.pid))

    def test_zero_exit_with_late_descendant_traceback_is_failed_with_real_zero_rc(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            child="import time; time.sleep(.2); print('Traceback (most recent call last)',flush=True); time.sleep(30)"
            code="import subprocess,sys; subprocess.Popen([sys.executable,'-c',%r])" % child
            job={'command':[sys.executable,'-c',code],'gpu':1,'attempt':str(p),'kind':'train',
                 'sample_seconds':.05,'monitor_group':True,'cleanup_grace_seconds':.2,
                 'descendant_grace_seconds':2}
            (p/'job.json').write_text(json.dumps(job))
            proc=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_localization_four_matrix.py'),
                                   '--worker-json',str(p/'job.json')],start_new_session=True,
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try: proc.wait(timeout=5)
            finally:
                if proc.poll() is None: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
            state=json.loads((p/'worker_state.json').read_text())
            self.assertNotEqual(proc.returncode,0)
            self.assertEqual(state['status'],'failed')
            self.assertEqual(int((p/'worker.rc').read_text()),0)
            self.assertEqual(self.controller.attempt_status(p), 'failed')
            self.assertFalse(self.controller.group_alive(proc.pid))

    def test_checkpoint_mmap_accepts_path_objects(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'tiny.pt'; torch.save({'x':torch.tensor([2])},p)
            result=self.evaluation.load_checkpoint(p)
            self.assertEqual(result['x'].item(),2)

    def test_incomplete_lpips_cannot_pass_evaluation(self):
        e=self.evaluation
        records=[{'frame_id':i, **{k:0.1 for k in ('lpips_raw','lpips_observed','ssim_raw','ssim_observed','psnr_raw','psnr_observed','psnr_raw_full','psnr_observed_full','depth_l1_raw','depth_l1_expected')}} for i in range(3)]
        self.assertTrue(e.metrics_complete({'frame_count':3,'frames':records},3))
        missing=dict(records[1]); del missing['depth_l1_expected']; records[1]=missing
        self.assertFalse(e.metrics_complete({'frame_count':3,'frames':records},3))
        records[1]['depth_l1_expected']=0.1
        records[1]['lpips_raw']=None
        self.assertFalse(e.metrics_complete({'frame_count':3,'frames':records},3))

if __name__ == '__main__':
    unittest.main()
