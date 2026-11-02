"""Four-arm fairness and formal-admission regressions (CPU only)."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / 'scripts' / (name + '.py')
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def pose(x=0):
    p = np.eye(4)
    p[0, 3] = x
    return p.tolist()


def rows(count=5):
    return [dict(frame_id=i, status='warmup' if i == 0 else 'tracked_local',
                 c2w=None if i == 0 else pose(i), references=[] if i < 2 else [i-1],
                 tracking_seconds=.1) for i in range(count)]


def refined(source):
    return [dict(frame_id=r['frame_id'], source_status=r['status'],
                 status='warmup' if r['c2w'] is None else 'fallback',
                 source_c2w=r['c2w'], c2w=r['c2w'], map_information_horizon=None,
                 map_version=0, available_frame_id=r['frame_id'],
                 refinement=dict(status='fallback', fallback=None if r['c2w'] is None else 'no_map',
                                 source_selected=True, updates=0)) for r in source]


class HybridMatrixTests(unittest.TestCase):
    def controller(self):
        module = load('run_flow4d_hybrid_matrix')
        self.assertIsNotNone(module, 'new four-arm controller is required')
        return module

    def evaluator(self):
        module = load('evaluate_flow4d_hybrid_matrix')
        self.assertIsNotNone(module, 'new causal mixed-camera evaluator is required')
        return module

    def test_exact_twelve_configs_and_twenty_four_render_stages(self):
        r = self.controller()
        self.assertEqual(r.ARMS, ('accepted', 'flow_init', 'map_refine', 'combined'))
        self.assertEqual(list(r.SCENES.values()), [332, 358, 677])
        for scene in r.SCENES:
            for arm in r.ARMS:
                cfg = r.config_validation(scene, arm)
                self.assertEqual(cfg['tracking']['localization_experiments']['flow_init'], arm in ('flow_init','combined'))
                self.assertEqual(cfg['mapping']['flow4d']['causal_pose_iterations'], 15 if arm in ('map_refine','combined') else 0)
        stages = r.stage_specs()
        self.assertEqual(len(stages), 36)
        self.assertEqual(sum(s[2] == 'train' for s in stages), 12)
        self.assertEqual(sum(s[2] == 'selected_online_mixed' for s in stages), 12)

    def test_each_fixed_control_mutation_is_rejected(self):
        r = self.controller()
        cfg = r.config_validation('bonn_synchronous', 'combined')
        mutations = [('max_frames', 160), ('stride', 2), ('cam.fx', 500),
                     ('tracking.depth_prior', 'sensor'), ('tracking.frontend.enable_loop', True),
                     ('tracking.frontend.enable_online_ba', True), ('tracking.backend.final_ba', True),
                     ('tracking.localization_experiments.bootstrap', False),
                     ('tracking.localization_experiments.ba_weights', False),
                     ('tracking.localization_experiments.information_keyframes', True),
                     ('tracking.localization_experiments.flow_init', False),
                     ('mapping.flow4d.causal_pose_iterations', 0), ('mapping.flow4d.init_iterations', 20),
                     ('mapping.flow4d.iterations', 1), ('mapping.flow4d.refine_iterations', 20),
                     ('mapping.flow4d.pose_window', 3), ('mapping.flow4d.prebirth_pose_iterations', 15),
                     ('mapping.flow4d.geometric_pose_window', 3), ('mapping.flow4d.rectify_depth', False),
                     ('mapping.flow4d.temporal_model', 'fourier'), ('mapping.flow4d.sampling_seed', 44)]
        for path, value in mutations:
            with self.subTest(path=path):
                changed = copy.deepcopy(cfg)
                target = changed
                keys = path.split('.')
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                with self.assertRaises(ValueError):
                    r.validate_config(changed, 'bonn_synchronous', 'combined')

    def test_admission_charges_preflight_and_orphans_and_memory(self):
        r = self.controller()
        self.assertFalse(r.can_admit(0, 'train', [], 50000, 18000, 3000))
        self.assertFalse(r.can_admit(1, 'train', ['train'], 24000, 18000, 3000))
        self.assertFalse(r.can_admit(2, 'eval', ['train'], 2999, 18000, 3000))
        self.assertTrue(r.can_admit(3, 'eval', ['train'], 3000, 18000, 3000))
        self.assertFalse(r.can_admit(3, 'train', ['train', 'eval'], 50000, 18000, 3000))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'preflight' / 'probe'
            p.mkdir(parents=True)
            (p / 'worker_state.json').write_text(json.dumps(dict(gpu=2, kind='train', pgid=123)))
            with mock.patch.object(r.worker_tools, 'attempt_status', return_value='orphaned'):
                owned = r.live_owned(Path(tmp))
            self.assertEqual(owned[2], ['train'])

    def test_source_gate_allows_only_two_new_harness_scripts(self):
        r = self.controller()
        gated = dict(head='old', files={'src/a.py':'x','run.py':'r','configs/a.yaml':'c','scripts/old.py':'o'},
                     native={'native':'n'}, weights={'weight':'w'}, python='python')
        current = copy.deepcopy(gated)
        current['head'] = 'new'
        current['files']['scripts/run_flow4d_hybrid_matrix.py'] = 'new'
        current['files']['scripts/evaluate_flow4d_hybrid_matrix.py'] = 'new'
        r.compare_gated_source(current, gated)
        for group, key in [('files','src/a.py'), ('files','configs/a.yaml'), ('files','scripts/old.py'), ('native','native'), ('weights','weight')]:
            changed = copy.deepcopy(current)
            changed[group][key] = 'changed'
            with self.subTest(group=group, key=key), self.assertRaises(RuntimeError):
                r.compare_gated_source(changed, gated)
        current['files']['src/new_algorithm.py'] = 'forbidden'
        with self.assertRaises(RuntimeError):
            r.compare_gated_source(current, gated)

    def test_missing_real_exit_never_complete(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'worker_state.json').write_text('{"status":"complete","returncode":0}')
            self.assertEqual(r.worker_tools.attempt_status(p, lambda: True), 'interrupted')
            (p / 'worker.rc').write_text('23')
            self.assertEqual(r.worker_tools.attempt_status(p, lambda: True), 'failed')

    def test_fallback_is_covered_and_camera_uses_causal_for_all_controls(self):
        e = self.evaluator()
        source = rows()
        for arm in ('accepted', 'flow_init', 'map_refine', 'combined'):
            selected = refined(source) if arm in ('map_refine', 'combined') else None
            cameras, origins = e.selected_cameras(source, selected, [pose(100+i) for i in range(5)], arm)
            self.assertEqual(cameras[0][0,3], 100)
            self.assertEqual(origins[0]['origin'], 'own_offline_fill_nononline')
            for i in range(1, 5):
                self.assertEqual(cameras[i][0,3], i)
                self.assertNotIn('offline', origins[i]['origin'])
            if selected:
                self.assertEqual(origins[1]['origin'], 'selected_refined_source_fallback')
        selected = refined(source)
        selected[2].update(status='refined', c2w=pose(9), map_information_horizon=1, map_version=1)
        selected[2]['refinement'].update(status='optimized', fallback=None, source_selected=False, updates=15)
        cameras, origins = e.selected_cameras(source, selected, [pose(100+i) for i in range(5)], 'combined')
        self.assertEqual(cameras[2][0,3], 9)
        self.assertEqual(origins[2]['origin'], 'selected_refined')

    def test_invalid_refined_journal_never_fills_tracked_holes(self):
        e = self.evaluator()
        source = rows()
        mutations = [lambda rs: rs.pop(), lambda rs: rs.__setitem__(2, rs[1]),
                     lambda rs: rs[2].update(source_status='tracked_keyframe'),
                     lambda rs: rs[2].update(source_c2w=pose(99)),
                     lambda rs: rs[2].update(c2w=pose(99)),
                     lambda rs: rs[0].update(c2w=pose(0)),
                     lambda rs: rs[2].update(map_information_horizon=2),
                     lambda rs: rs[2].update(map_information_horizon=3),
                     lambda rs: rs[2].update(available_frame_id=3),
                     lambda rs: rs[2].update(frame_id=2.),
                     lambda rs: rs[2]['refinement'].update(max_observation_frame=2),
                     lambda rs: rs[2].update(status='refined')]
        for change in mutations:
            selected = refined(source)
            change(selected)
            with self.subTest(change=change), self.assertRaises(ValueError):
                e.selected_cameras(source, selected, [pose(100+i) for i in range(5)], 'map_refine')

    def test_source_missing_or_fabricated_warmup_pose_fails(self):
        e = self.evaluator()
        for bad in (rows()[:-1], rows()):
            if len(bad) == 5:
                bad[0]['c2w'] = pose()
            with self.assertRaises(ValueError):
                e.selected_cameras(bad, None, [pose() for _ in range(5)], 'accepted')

    def test_four_arm_intersections_include_fallback_and_union_nodes(self):
        e = self.evaluator()
        sources = {a: rows(7) for a in e.ARMS}
        sources['flow_init'][2].update(status='failed', c2w=None)
        sources['map_refine'][3].update(status='failed', c2w=None)
        support = e.common_support(7, {a:[i] for i,a in enumerate(e.ARMS)}, sources)
        self.assertEqual(support['common_nontraining_frame_ids'], [4,5,6])
        self.assertEqual(support['common_tracked_frame_ids'], [1,4,5,6])
        self.assertEqual(support['common_online_nontraining_frame_ids'], [4,5,6])

    def test_aggregate_requires_exact_finite_metric_support(self):
        e = self.evaluator()
        records = [dict(frame_id=i, **{k:.5 for k in e.METRICS}) for i in range(4)]
        self.assertEqual(e.aggregate(records, [1,3])['lpips_raw']['coverage'], 2)
        for key in ('lpips_raw','depth_l1_expected'):
            bad = copy.deepcopy(records)
            bad[3][key] = None
            with self.assertRaises(ValueError):
                e.aggregate(bad, [1,3])
        with self.assertRaises(ValueError):
            e.aggregate(records[:-1], [1,3])

    def test_adapter_pins_own_config_and_pose_origins(self):
        e = self.evaluator()
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp)/'run', Path(tmp)/'adapter'
            (run/'traj').mkdir(parents=True)
            (run/'cfg.yaml').write_text('scene: test\n')
            (run/'traj/est_poses_full.txt').write_text(''.join(f'{i} {100+i} 0 0 0 0 0 1\n' for i in range(5)))
            (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows()))
            (run/'causal_metadata.json').write_text('{"status":"complete"}')
            e.make_adapter(run, out, 'accepted', 5)
            manifest = json.loads((out/'adapter_manifest.json').read_text())
            self.assertEqual(manifest['scope'], 'selected_online_mixed')
            self.assertEqual(manifest['nononline_filled_frame_ids'], [0])
            table = np.loadtxt(out/'traj/est_poses_full.txt')
            self.assertEqual(table[1,1], 1)
            self.assertEqual(manifest['trajectory_sha256'], e.sha(out/'traj/est_poses_full.txt'))
            self.assertEqual((out/'cfg.yaml').read_bytes(), (run/'cfg.yaml').read_bytes())

    def test_gate_refuses_missing_receipt_before_gpu_query(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises((ValueError, FileNotFoundError)):
            r.validate_native_gates(Path(tmp)/'missing.json', {})

    def test_refined_completion_metadata_required_even_when_rows_complete(self):
        e = self.evaluator()
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows()))
            (run/'causal_metadata.json').write_text('{"status":"complete"}')
            selected = refined(rows())
            (run/'refined_trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
            metadata = dict(status='complete',total_records=5,expected_inputs=5,
                completion_scope='online_per_input_journal_only',ground_truth_used=False,
                counts={'warmup':1,'fallback':4})
            path = run/'refined_metadata.json'
            path.write_text(json.dumps(metadata))
            self.assertEqual(len(e.journals(run,5,'map_refine')[1]),5)
            for key, value in [('total_records',4),('expected_inputs',4),('status','running'),
                               ('completion_scope','full_run'),('ground_truth_used',True),('counts',{})]:
                changed = dict(metadata,**{key:value})
                path.write_text(json.dumps(changed))
                with self.subTest(key=key),self.assertRaises(ValueError):
                    e.journals(run,5,'map_refine')

    def test_adapter_validation_recomputes_pose_origins_not_only_declared_hashes(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            run, adapter = Path(tmp)/'run',Path(tmp)/'adapter'
            (run/'traj').mkdir(parents=True)
            (run/'cfg.yaml').write_text('scene: test\n')
            (run/'traj/est_poses_full.txt').write_text(''.join(f'{i} {100+i} 0 0 0 0 0 1\n' for i in range(5)))
            (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows()))
            (run/'causal_metadata.json').write_text('{"status":"complete"}')
            r.evaluation.make_adapter(run,adapter,'accepted',5)
            r.validate_adapter(adapter,run,'accepted',5)
            table = adapter/'traj/est_poses_full.txt'
            table.write_text(''.join(f'{i} {100+i} 0 0 0 0 0 1\n' for i in range(5)))
            manifest = json.loads((adapter/'adapter_manifest.json').read_text())
            manifest['trajectory_sha256'] = r.digest(table)
            (adapter/'adapter_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'immutable online journals'):
                r.validate_adapter(adapter,run,'accepted',5)

    def test_input_hash_catches_same_stat_content_mutation(self):
        r = self.controller()
        import os
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'input'
            p.write_text('one')
            stat = p.stat()
            inputs = {'scene':{'files':{str(p):dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=r.digest(p))}}}
            r.verify_inputs(inputs,full=True)
            p.write_text('two')
            os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            with self.assertRaisesRegex(RuntimeError,'input hash changed'):
                r.verify_inputs(inputs,full=True)

    def test_seal_is_checked_after_collection(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(r,'require_complete_matrix',return_value=({},{})), \
             mock.patch.object(r.evaluation,'collect'), \
             mock.patch.object(r,'verify_formal_seal',side_effect=RuntimeError('runtime changed')):
            with self.assertRaisesRegex(RuntimeError,'runtime changed'):
                r.collect_complete(Path(tmp))
            self.assertFalse((Path(tmp)/'completion_receipt.json').exists())

    def test_late_activation_missing_gradient_and_disabled_leak_rejected(self):
        r = self.controller()
        import inspect
        self.assertIn('require_positive',inspect.signature(r.check_activation).parameters)
        source = rows()
        selected = refined(source)
        with self.assertRaisesRegex(ValueError,'never selected'):
            r.check_activation(source,selected,'map_refine',require_positive=True)
        selected[2].update(status='refined')
        selected[2]['refinement'].update(updates=15,max_translation_gradient=1)
        with self.assertRaisesRegex(ValueError,'rotation_gradient'):
            r.check_activation(source,selected,'map_refine',require_positive=True)
        selected[2]['refinement']['max_rotation_gradient'] = 1
        r.check_activation(source,selected,'map_refine',require_positive=True)
        source[1]['flow_initialization'] = {'status':'accepted'}
        with self.assertRaisesRegex(ValueError,'disabled control'):
            r.check_activation(source,None,'accepted')

    def test_formal_provenance_rejects_source_and_commit_mismatches(self):
        r = self.controller()
        runtime = dict(head='formal', files={'src/tracker.py':'abc'})
        good = dict(commit='formal',source_hashes={'src/tracker.py':'abc'},ground_truth_used=False)
        self.assertTrue(hasattr(r,'validate_provenance'), 'formal stage must validate source journals against seal')
        r.validate_provenance(good,runtime)
        for changed in [dict(good,commit='other'),dict(good,source_hashes={'src/tracker.py':'changed'}),
                        dict(good,source_hashes={})]:
            with self.assertRaises(ValueError):
                r.validate_provenance(changed,runtime)

    def test_plot_receipt_records_exact_panel_data_and_output_hashes(self):
        e = self.evaluator()
        self.assertTrue(hasattr(e,'plot_data'), 'plots need machine-readable source data for independent audit')
        data = e.plot_data([
            dict(scene=s,arm=a,cameras=c,support='common_nontraining',metric='psnr_observed',mean=10+i,coverage=3)
            for s in e.SCENES for i,a in enumerate(e.ARMS) for c in e.RENDER_SCOPES],
            [dict(scene=s,arm=a,scope='selected_online_common',ate_rmse_m=.01*i)
             for s in e.SCENES for i,a in enumerate(e.ARMS)])
        self.assertEqual(data['arms'],list(e.ARMS))
        self.assertEqual(data['panels'][0]['series']['own_source'],[10,11,12,13])

    def test_native_receipt_validates_underlying_stages_hashes_activation_and_invariance(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runtime = dict(head='gate',files={'src/tracker.py':'source'},native={},weights={},python='python')
            seal = base/'gated.json'
            seal.write_text(json.dumps(runtime))
            stages = {}
            provenance = dict(commit='gate',source_hashes={'src/tracker.py':'source'},ground_truth_used=False)
            for arm in ('flow_init','map_refine','combined'):
                attempt = base/arm
                run = attempt/'run'/'scene'
                (run/'traj').mkdir(parents=True)
                (run/'flow4d').mkdir()
                source = rows(160)
                if arm in ('flow_init','combined'):
                    for row in source:
                        row['flow_initialization'] = dict(frame_id=row['frame_id'],status='accepted',seed_used='flow_init')
                selected = refined(source)
                selected[2].update(status='refined',map_information_horizon=1,map_version=1)
                selected[2]['refinement'].update(status='optimized',fallback=None,source_selected=False,
                    updates=15,max_translation_gradient=1,max_rotation_gradient=1)
                trajectory = ''.join(f'{i} 0 0 0 0 0 0 1\n' for i in range(160))
                (run/'traj/est_poses_full.txt').write_text(trajectory)
                (run/'gt_poses.txt').write_text(trajectory)
                (run/'cfg.yaml').write_text('{}')
                (run/'flow4d/flow4d_map.pt').write_bytes(b'fixture')
                (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in source))
                (run/'causal_metadata.json').write_text(json.dumps(dict(provenance,status='complete')))
                (run/'flow4d/final_refine_manifest.json').write_text(json.dumps(dict(provenance,status='complete',iterations=20)))
                (run/'flow4d/refinement.jsonl').write_text(''.join(json.dumps(dict(iteration=i,objective=.1,
                    seconds=.1,gaussians=3,frame_ids=[1,2]))+'\n' for i in range(1,21)))
                if arm in ('map_refine','combined'):
                    (run/'refined_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in selected))
                    (run/'refined_metadata.json').write_text(json.dumps(dict(provenance,status='complete',total_records=160,
                        expected_inputs=160,completion_scope='online_per_input_journal_only',
                        counts={'warmup':1,'fallback':158,'refined':1})))
                native_job = dict(command=['native'],gpu=1,kind='train',gpu_uuid='GPU-test')
                (attempt/'job.json').write_text(json.dumps(native_job))
                (attempt/'worker_state.json').write_text(json.dumps(dict(status='complete',returncode=0,**native_job,
                    supervisor_pid=99999991,supervisor_start='123',pgid=99999991,worker_pid=99999992,
                    worker_start='124',started_unix=1.,finished_unix=2.,seconds=1.)))
                (attempt/'worker.rc').write_text('0')
                stages[arm] = dict(attempt=str(attempt),run=str(run),
                    worker_state_sha256=r.digest(attempt/'worker_state.json'),frame_count=160,final_refine_iterations=20,
                    complete=True,owned_group_exited=True,activation={key:1 for key in
                    ('flow_attempts','flow_accepted','candidate_seed_uses','scratch_seed_uses','refined_inputs',
                     'updated_inputs','completed_15step_inputs','max_translation_gradient','max_rotation_gradient')})
                stages[arm]['activation'].update(horizon_violations=0,source_mismatches=0,fallback_mismatches=0)
            inv = base/'invariance.json'
            inv.write_text('{"passed":true}')
            receipt = dict(schema='flow-droid.hybrid-native-gates.v1',passed=True,
                gated_source_seal={'path':str(seal),'sha256':r.digest(seal)},stages=stages,
                invariance=dict(receipt_path=str(inv),receipt_sha256=r.digest(inv),passed=True,
                    frozen_map_invariant=True,optimizer_invariant=True,native_camera_gradient_nonzero=True,owned_group_exited=True))
            path = base/'receipt.json'
            def verify(value):
                path.write_text(json.dumps(value))
                return r.validate_native_gates(path,runtime)
            self.assertTrue(verify(receipt)['passed'])
            for section, key, value in [('stage','complete',False),('stage','frame_count',159),
                    ('activation','completed_15step_inputs',0),('activation','horizon_violations',1),
                    ('activation','max_rotation_gradient',float('inf')),
                    ('invariance','optimizer_invariant',False)]:
                changed = copy.deepcopy(receipt)
                target = changed['invariance'] if section=='invariance' else changed['stages']['combined']
                if section=='activation':
                    target = target['activation']
                target[key] = value
                with self.subTest(section=section,key=key),self.assertRaises(ValueError):
                    verify(changed)
            (base/'combined'/'worker.rc').unlink()
            with self.assertRaisesRegex(ValueError,'real successful'):
                verify(receipt)

    def test_render_run_is_own_completed_training_not_other_arm(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'require_own_run'),'render source must be bound to own completed training')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root/'jobs/scene/accepted/train/attempt-001'
            own.mkdir(parents=True)
            r.require_own_run(root,'scene','accepted',own/'run/scene')
            with self.assertRaises(ValueError):
                r.require_own_run(root,'scene','accepted',root/'jobs/scene/combined/train/attempt-001/run/scene')

    def test_formal_all_fallback_is_valid_negative_evidence(self):
        r = self.controller()
        source = rows()
        try:
            r.check_activation(source,refined(source),'map_refine')
        except ValueError as exc:
            self.fail(f'complete all-fallback negative evidence rejected: {exc}')
        for row in source:
            row['flow_initialization'] = dict(frame_id=row['frame_id'],status='fallback',seed_used='legacy')
        r.check_activation(source,refined(source),'combined')
        with self.assertRaisesRegex(ValueError,'never activated'):
            r.check_activation(source,refined(source),'combined',require_positive=True)

    def test_final_manifest_needs_every_actual_refinement_iteration(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'validate_refinement_records'),'manifest alone cannot prove final4500 work')
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'flow4d').mkdir()
            path = run/'flow4d/refinement.jsonl'
            records = [dict(iteration=i,objective=.1,seconds=.1,gaussians=3,frame_ids=[1,2]) for i in range(1,21)]
            path.write_text(''.join(json.dumps(row)+'\n' for row in records))
            r.validate_refinement_records(run,20,5)
            for bad in [records[:-1], records[:3]+records[4:], [dict(records[0],objective=float('nan'))]+records[1:]]:
                path.write_text(''.join(json.dumps(row)+'\n' for row in bad))
                with self.assertRaises(ValueError):
                    r.validate_refinement_records(run,20,5)

    def test_dryrun_has_no_output_side_effect_or_gpu_requirement(self):
        import os
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'uncreated'
            env = dict(os.environ,CUDA_VISIBLE_DEVICES='')
            result = subprocess.run([sys.executable,str(ROOT/'scripts/run_flow4d_hybrid_matrix.py'),
                '--root',str(output)],cwd=ROOT,env=env,text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(result.stdout)['mode'],'dry-run')
            self.assertFalse(output.exists())

    def test_formal_training_stage_requires_real_exit_final_map_work_and_source_seal(self):
        r = self.controller()
        import torch
        from src import config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene,arm = 'bonn_synchronous','accepted'
            attempt = root/'jobs'/scene/arm/'train/attempt-001'
            run = attempt/'run'/scene
            (run/'traj').mkdir(parents=True)
            (run/'flow4d').mkdir()
            provenance = dict(commit='formal',source_hashes={'src/tracker.py':'abc'},ground_truth_used=False)
            source = rows(332)
            trajectory = ''.join(f'{i} {i} 0 0 0 0 0 1\n' for i in range(332))
            (run/'traj/est_poses_full.txt').write_text(trajectory)
            (run/'gt_poses.txt').write_text(trajectory)
            config.save_config(r.config_validation(scene,arm),str(run/'cfg.yaml'))
            (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in source))
            (run/'causal_metadata.json').write_text(json.dumps(dict(provenance,status='complete')))
            manifest = dict(provenance,status='complete',iterations=4500,seed=43,training_frame_ids=[0,1,2])
            (run/'flow4d/final_refine_manifest.json').write_text(json.dumps(manifest))
            (run/'flow4d/refinement.jsonl').write_text(''.join(json.dumps(dict(iteration=i,objective=.1,
                seconds=.1,gaussians=3,frame_ids=[0,1,2]))+'\n' for i in range(1,4501)))
            (run/'flow4d/mapping.jsonl').write_text(json.dumps(dict(frame_id=0,iterations=1050,born=3))+'\n')
            (run/'flow4d/refinement_work.json').write_text('{}')
            torch.save(dict(nframes=332,refinement_completed=True,kf_list=[0,1,2],
                global_iteration=5000,state={'dygs':torch.tensor([False,False,True])}),run/'flow4d/flow4d_map.pt')
            (root/'source_seal.json').write_text(json.dumps({'runtime':{'head':'formal','files':{'src/tracker.py':'abc'}}}))
            command = r.stage_command(attempt,scene,arm,'train',None)
            job = dict(scene=scene,arm=arm,stage='train',gpu=1,kind='train',gpu_uuid='GPU-test',command=command,
                source_seal_sha256=r.digest(root/'source_seal.json'))
            (attempt/'job.json').write_text(json.dumps(job))
            state = dict(status='complete',returncode=0,command=command,gpu=1,kind='train',gpu_uuid='GPU-test',
                supervisor_pid=99999991,supervisor_start='123',pgid=99999991,
                worker_pid=99999992,worker_start='124',started_unix=1.,finished_unix=2.,seconds=1.)
            (attempt/'worker_state.json').write_text(json.dumps(state))
            (attempt/'worker.rc').write_text('0')
            self.assertEqual(r.status_for(root,scene,arm,'train')[1],'complete')
            self.assertEqual(json.loads((attempt/'training_evidence.json').read_text())['gaussians'],dict(total=3,dynamic=1,static=2))
            # Complete online metadata cannot replace automatic final4500 work.
            (run/'flow4d/final_refine_manifest.json').write_text(json.dumps(dict(manifest,iterations=20)))
            self.assertEqual(r.status_for(root,scene,arm,'train')[1],'invalid')
            (run/'flow4d/final_refine_manifest.json').write_text(json.dumps(manifest))
            (attempt/'worker.rc').unlink()
            self.assertEqual(r.status_for(root,scene,arm,'train')[1],'interrupted')

    def test_incomplete_worker_timing_or_command_receipt_cannot_pass_formal_stage(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'validate_worker_receipt'),'formal exits require full real worker identity/command/timing receipt')
        job = dict(command=['python','run.py'],gpu=1,kind='train',gpu_uuid='GPU-test')
        state = dict(status='complete',returncode=0,**job,supervisor_pid=123,supervisor_start='12',pgid=123,
            worker_pid=124,worker_start='13',started_unix=1.,finished_unix=2.,seconds=1.)
        r.validate_worker_receipt(state,job)
        for key,value in [('command',['different']),('gpu',0),('seconds',None),('finished_unix',None),
                          ('supervisor_start',None),('returncode',23),('pgid',124)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.validate_worker_receipt(dict(state,**{key:value}),job)

    def test_render_receipt_requires_actual_nodes_masks_finite_frames_and_recomputed_means(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'validate_render_payload'),'render collection must validate declared masks and aggregates')
        records = [dict(frame_id=i,training=i==0,**{k:.5 for k in r.evaluation.METRICS}) for i in range(3)]
        pins = {'checkpoint':'map','trajectory':'traj','effective_config':'cfg','evaluator':'eval'}
        payload = dict(frame_count=3,evaluated_frame_ids=[0,1,2],training_frame_ids=[0],pose_source='source',
            frames=records,hashes=pins,lpips='alexnet, full image',metric_masks=r.RENDER_MASKS,
            mean_all={k:.5 for k in r.evaluation.METRICS},mean_nontraining={k:.5 for k in r.evaluation.METRICS})
        r.validate_render_payload(payload,3,[0],pins)
        changes = [lambda p:p['frames'][1].update(training=True),lambda p:p['mean_all'].update(lpips_raw=.7),
            lambda p:p['metric_masks'].update(depth_l1_expected='all pixels'),
            lambda p:p['frames'][1].update(lpips_raw=None),lambda p:p['hashes'].update(trajectory='wrong'),
            lambda p:p.update(training_frame_ids=[0,1]),lambda p:p.update(lpips='unavailable')]
        for mutate in changes:
            changed = copy.deepcopy(payload)
            mutate(changed)
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                r.validate_render_payload(changed,3,[0],pins)

    def test_admission_reserve_cannot_undercut_measured_native_or_full_peak(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'admission_limits'),'measured peaks must govern actual admission reserve')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root/'preflight/native'
            native.mkdir(parents=True)
            (native/'worker_state.json').write_text(json.dumps(dict(peak_nvml_mib=13000,kind='train')))
            full = root/'jobs/scene/accepted/own_source/attempt-001'
            full.mkdir(parents=True)
            (full/'worker_state.json').write_text(json.dumps(dict(peak_nvml_mib=7000,kind='eval')))
            gates = {'stages':{'flow_init':{'attempt':str(native)}}}
            limits = r.admission_limits(root,gates,1000,1000)
            self.assertEqual(limits,{'train':14024,'eval':8024})

    def adapter_fixture(self, root, r):
        run, adapter = root/'run',root/'adapter'
        (run/'traj').mkdir(parents=True)
        (run/'cfg.yaml').write_text('scene: test\n')
        (run/'traj/est_poses_full.txt').write_text(''.join(f'{i} {100+i} 0 0 0 0 0 1\n' for i in range(5)))
        source = rows()
        selected = refined(source)
        selected[2] = copy.deepcopy(selected[2])
        selected[2].update(status='refined',map_information_horizon=1,map_version=1)
        selected[2]['refinement'].update(status='optimized',fallback=None,source_selected=False,updates=15)
        camera = np.asarray(pose(2))
        camera[:3,:3] = [[.9738989472389221,.07919721305370331,.2127169370651245],
            [-.08243723213672638,.996576189994812,.006391481496393681],
            [-.21148227155208588,-.023760350421071053,.977092981338501]]
        selected[2]['c2w'] = camera.tolist()
        for name, value in [('causal_trajectory.jsonl',source),('refined_trajectory.jsonl',selected)]:
            (run/name).write_text(''.join(json.dumps(row)+'\n' for row in value))
        (run/'causal_metadata.json').write_text('{"status":"complete"}')
        (run/'refined_metadata.json').write_text(json.dumps(dict(status='complete',total_records=5,
            expected_inputs=5,completion_scope='online_per_input_journal_only',ground_truth_used=False,
            counts={'warmup':1,'fallback':3,'refined':1})))
        r.evaluation.make_adapter(run,adapter,'map_refine',5)
        return run,adapter

    def test_adapter_accepts_exact_quaternion_codec_of_valid_float32_rotation(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            run,adapter = self.adapter_fixture(Path(tmp),r)
            _, actual = r.evaluation.load_registered_tum(adapter/'traj/est_poses_full.txt',index_column=True)
            selected = r.evaluation.read_rows(run/'refined_trajectory.jsonl')
            self.assertGreater(np.max(np.abs(actual[2]-selected[2]['c2w'])),1e-7)
            try:
                r.validate_adapter(adapter,run,'map_refine',5)
            except ValueError as exc:
                self.fail(f'exact producer quaternion serialization was rejected: {exc}')

    def test_codec_validation_still_rejects_rehashed_pose_id_origin_and_input_mutations(self):
        from scipy.spatial.transform import Rotation
        r = self.controller()
        for mutation in ('translation','rotation','ids','duplicate','nonfinite','origin','hash','source','fallback'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as tmp:
                run,adapter = self.adapter_fixture(Path(tmp),r)
                table_path = adapter/'traj/est_poses_full.txt'
                table = np.loadtxt(table_path)
                manifest_path = adapter/'adapter_manifest.json'
                manifest = r.read_json(manifest_path)
                if mutation in ('translation','rotation','ids','duplicate','nonfinite','hash'):
                    if mutation in ('translation','hash'): table[2,1] += 1e-6
                    elif mutation=='rotation':
                        table[2,4:] = (Rotation.from_rotvec([0,0,2e-5])*Rotation.from_quat(table[2,4:])).as_quat()
                    elif mutation=='ids': table[[1,2]] = table[[2,1]]
                    elif mutation=='duplicate': table[2,0] = 1
                    else: table[2,1] = np.nan
                    np.savetxt(table_path,table,fmt=['%d']+['%.17g']*7)
                    if mutation!='hash': manifest['trajectory_sha256'] = r.digest(table_path)
                elif mutation=='origin':
                    p = adapter/'pose_origins.jsonl'
                    origins = r.evaluation.read_rows(p)
                    origins[2]['origin'] = 'immutable_causal_source'
                    p.write_text(''.join(json.dumps(row)+'\n' for row in origins))
                    manifest['origins_sha256'] = r.digest(p)
                else:
                    p = run/'refined_trajectory.jsonl'
                    selected = r.evaluation.read_rows(p)
                    selected[1]['source_c2w' if mutation=='source' else 'c2w'][0][0] += 3e-7
                    p.write_text(''.join(json.dumps(row)+'\n' for row in selected))
                    manifest['inputs']['refined_trajectory.jsonl']['sha256'] = r.digest(p)
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): r.validate_adapter(adapter,run,'map_refine',5)

    def enter_patch(self, patch):
        value = patch.start()
        self.addCleanup(patch.stop)
        return value

    def compatibility_fixture(self, root, r, change_evaluator=True):
        repo, matrix = root/'repo',root/'matrix'
        repo.mkdir(); matrix.mkdir()
        def git(*args):
            return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
        git('init','-q'); git('config','user.email','fixture@example.invalid'); git('config','user.name','Fixture')
        controller = 'scripts/run_flow4d_hybrid_matrix.py'
        evaluator = 'scripts/evaluate_flow4d_hybrid_matrix.py'
        (repo/'.gitignore').write_text('pretrained/\n')
        for name in (controller,evaluator,'src/tracker.py','configs/fixture.yaml','pretrained/droid.pth','pretrained/raft-things.pth'):
            p = repo/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(name+' old\n')
        git('add','.'); git('commit','-qm','old source')
        native = root/'native.so'; native.write_bytes(b'original native')
        self.enter_patch(mock.patch.object(r,'ROOT',repo))
        self.enter_patch(mock.patch.object(r.worker_tools,'ROOT',repo))
        self.enter_patch(mock.patch.object(r.worker_tools.importlib.util,'find_spec',return_value=SimpleNamespace(origin=str(native))))
        self.enter_patch(mock.patch.object(r,'evaluation_weight_seal',return_value={'evaluation':'original'}))
        runtime = r.worker_tools.source_seal()
        gates = root/'native_gates.json'; gates.write_text('passed native gates')
        seal = dict(runtime=runtime,evaluation_weights={'evaluation':'original'},
                    native_gates={'path':str(gates),'sha256':r.digest(gates)})
        seal_path = matrix/'source_seal.json'; seal_path.write_text(json.dumps(seal))
        raw = root/'input.raw'; raw.write_text('original input')
        stat = raw.stat()
        (matrix/'input_seal.json').write_text(json.dumps({'scene':{'files':{str(raw):dict(
            size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=r.digest(raw))}}}))
        self.enter_patch(mock.patch.object(r,'COLLECTION_ORIGINAL_SEAL_SHA256',r.digest(seal_path),create=True))
        self.enter_patch(mock.patch.object(r,'COLLECTION_ORIGINAL_CONTROLLER_SHA256',runtime['files'][controller],create=True))
        self.enter_patch(mock.patch.object(r,'COLLECTION_ORIGINAL_EVALUATOR_SHA256',runtime['files'][evaluator],create=True))
        self.enter_patch(mock.patch.object(r,'COLLECTION_ORIGINAL_INPUT_SEAL_SHA256',r.digest(matrix/'input_seal.json'),create=True))
        (repo/controller).write_text('reviewed controller\n')
        if change_evaluator:
            (repo/evaluator).write_text('reviewed evaluator collection entry\n')
        git('add',controller,evaluator); git('commit','-qm','reviewed fix')
        reviewed_commit = git('rev-parse','HEAD')
        (repo/'review-notes.md').write_text('later docs only')
        git('add','.'); git('commit','-qm','documentation')
        review = root/'review.json'; review.write_text('independent review passed')
        receipt = dict(schema='flow-droid.hybrid-collection-compatibility.v1',
            worktree=str(repo.resolve()),artifact_root=str(matrix.resolve()),
            original_head=runtime['head'],source_seal_sha256=r.digest(seal_path),
            input_seal_sha256=r.digest(matrix/'input_seal.json'),
            original_controller_sha256=runtime['files'][controller],
            original_evaluator_sha256=runtime['files'][evaluator],
            reviewed_controller_sha256=r.digest(repo/controller),reviewed_commit=reviewed_commit,
            reviewed_evaluator_sha256=r.digest(repo/evaluator),
            independent_review={'path':str(review),'sha256':r.digest(review)})
        receipt_path = root/'compatibility.json'
        def save_receipt(value=receipt):
            receipt_path.write_text(json.dumps(value))
            return (receipt_path,r.digest(receipt_path))
        return repo,matrix,seal,receipt,save_receipt,git

    def test_collection_compatibility_accepts_only_reviewed_controller_with_later_docs_head(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'verify_collection_seal'),'collection needs a pinned single-controller exception')
        with tempfile.TemporaryDirectory() as tmp:
            repo,root,seal,receipt,save,git = self.compatibility_fixture(Path(tmp),r)
            result = r.verify_collection_seal(root,seal,save())
            self.assertEqual(result['collection_head'],git('rev-parse','HEAD'))
            self.assertNotEqual(result['collection_head'],receipt['reviewed_commit'])
            with self.assertRaises(RuntimeError): r.verify_formal_seal(seal)
            for key in ('original_head','source_seal_sha256','input_seal_sha256','original_controller_sha256',
                        'original_evaluator_sha256','reviewed_controller_sha256','reviewed_evaluator_sha256',
                        'reviewed_commit','worktree','artifact_root'):
                changed = copy.deepcopy(receipt); changed[key] = 'wrong'
                with self.subTest(key=key),self.assertRaises((RuntimeError,ValueError)):
                    r.verify_collection_seal(root,seal,save(changed))
            compatibility = save()
            Path(receipt['independent_review']['path']).write_text('changed review')
            with self.assertRaises(RuntimeError): r.verify_collection_seal(root,seal,compatibility)

    def test_collection_compatibility_rejects_any_other_source_addition_or_dependency_change(self):
        r = self.controller()
        self.assertTrue(hasattr(r,'verify_collection_seal'),'collection needs exact old runtime set and bytes')
        for change in ('source','addition','controller','evaluator','native','weights','python','evaluation','gates','seal','receipt','dirty'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                repo,root,seal,receipt,save,git = self.compatibility_fixture(Path(tmp),r)
                compatibility = save()
                if change in ('source','addition','controller','evaluator','dirty'):
                    name = {'source':'src/tracker.py','addition':'scripts/new.py',
                        'controller':'scripts/run_flow4d_hybrid_matrix.py',
                        'evaluator':'scripts/evaluate_flow4d_hybrid_matrix.py','dirty':'notes.md'}[change]
                    (repo/name).write_text('changed')
                    if change!='dirty': git('add','.'); git('commit','-qm','unreviewed change')
                elif change in ('native','weights'):
                    pin = next(iter(seal['runtime'][change].values())); Path(pin['path']).write_text('changed')
                elif change=='python': self.enter_patch(mock.patch.object(r.worker_tools,'PYTHON','different python'))
                elif change=='evaluation': self.enter_patch(mock.patch.object(r,'evaluation_weight_seal',return_value={}))
                elif change=='gates': Path(seal['native_gates']['path']).write_text('changed')
                elif change=='seal': (root/'source_seal.json').write_text('{}')
                else: compatibility[0].write_text('{}')
                with self.assertRaises(RuntimeError): r.verify_collection_seal(root,seal,compatibility)

    def test_new_receipt_cannot_reseal_second_runtime_change_or_unreviewed_commit_history(self):
        r = self.controller()
        for change in ('reseal','reviewed_source','reviewed_addition','reviewed_controller','reviewed_evaluator','unrelated_commit'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                repo,root,seal,receipt,save,git = self.compatibility_fixture(Path(tmp),r)
                if change=='unrelated_commit':
                    receipt['reviewed_commit'] = git('commit-tree','HEAD^{tree}','-m','unrelated root')
                else:
                    name = {'reviewed_addition':'scripts/other.py',
                        'reviewed_controller':'scripts/run_flow4d_hybrid_matrix.py',
                        'reviewed_evaluator':'scripts/evaluate_flow4d_hybrid_matrix.py'}.get(change,'src/tracker.py')
                    (repo/name).write_text('second runtime change')
                    git('add','.'); git('commit','-qm','second runtime change')
                    receipt['reviewed_commit'] = git('rev-parse','HEAD')
                    if change=='reseal':
                        seal['runtime']['files'][name] = r.digest(repo/name)
                        (root/'source_seal.json').write_text(json.dumps(seal))
                        receipt['source_seal_sha256'] = r.digest(root/'source_seal.json')
                    else:
                        if change=='reviewed_addition': (repo/name).unlink()
                        else: git('checkout',receipt['reviewed_commit']+'^','--',name)
                        if change in ('reviewed_controller','reviewed_evaluator'):
                            (repo/name).write_text('reviewed controller\n' if change=='reviewed_controller'
                                                  else 'reviewed evaluator collection entry\n')
                        git('add','.'); git('commit','-qm','restore original runtime')
                with self.assertRaises(RuntimeError): r.verify_collection_seal(root,seal,save())

    def test_original_input_seal_cannot_be_replaced_even_with_refreshed_receipt(self):
        r = self.controller()
        for mutation in ('empty','omitted','updated'):
            for refresh in (False,True):
                with self.subTest(mutation=mutation,refresh=refresh),tempfile.TemporaryDirectory() as tmp:
                    repo,root,seal,receipt,save,git = self.compatibility_fixture(Path(tmp),r,change_evaluator=False)
                    r.verify_collection_seal(root,seal,save())
                    path = root/'input_seal.json'
                    inputs = r.read_json(path)
                    if mutation=='empty': inputs = {}
                    elif mutation=='omitted': inputs['scene']['files'] = {}
                    else:
                        name,pin = next(iter(inputs['scene']['files'].items()))
                        Path(name).write_text('replacement input')
                        stat = Path(name).stat()
                        pin.update(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=r.digest(name))
                    path.write_text(json.dumps(inputs))
                    if refresh: receipt['input_seal_sha256'] = r.digest(path)
                    with self.assertRaises(RuntimeError): r.verify_collection_seal(root,seal,save())

    def test_real_evaluator_collect_reentry_preserves_strict_and_pinned_modes(self):
        from scripts import run_flow4d_hybrid_matrix as r
        for mode in ('strict','compatibility','input_changed_during_collection'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                repo,root,seal,receipt,save,git = self.compatibility_fixture(Path(tmp),r)
                compatibility = None if mode=='strict' else save()
                if compatibility is None:
                    seal['runtime'] = r.worker_tools.source_seal()
                    (root/'source_seal.json').write_text(json.dumps(seal))
                for arm in r.ARMS:
                    run = root/'runs'/arm
                    run.mkdir(parents=True)
                    source = rows(3)
                    (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in source))
                    (run/'causal_metadata.json').write_text('{"status":"complete"}')
                    if arm in r.evaluation.REFINED_ARMS:
                        (run/'refined_trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in refined(source)))
                        (run/'refined_metadata.json').write_text(json.dumps(dict(status='complete',total_records=3,
                            expected_inputs=3,completion_scope='online_per_input_journal_only',ground_truth_used=False,
                            counts={'warmup':1,'fallback':2})))
                    base = root/'evaluation/scene'/arm
                    (base/'training').mkdir(parents=True)
                    (base/'training/training_evidence.json').write_text(json.dumps(dict(run=str(run),training_frame_ids=[0])))
                    for scope in r.RENDER_SCOPES:
                        (base/scope).mkdir()
                        (base/scope/'metrics.json').write_text(json.dumps(dict(frames=[dict(frame_id=i,
                            **{key:.5 for key in r.evaluation.METRICS}) for i in range(3)],metric_masks={},hashes={})))
                tr = dict(scopes={scope:dict(matched=2,ate={'rmse_m':.1},rpe_fixed_time=dict(
                    translation_rmse_m=.1,rotation_rmse_deg=.1,pairs=[[1,2]]))
                    for scope in ('causal_source_common','selected_online_common')})
                def trajectory(*args):
                    if mode=='input_changed_during_collection': (root/'input_seal.json').write_text('{}')
                    return tr
                with mock.patch.object(r,'stage_specs',return_value=[]), \
                     mock.patch.object(r,'live_owned',return_value={}), \
                     mock.patch.object(r.evaluation,'SCENES',{'scene':3}), \
                     mock.patch.object(r.evaluation,'trajectory',side_effect=trajectory), \
                     mock.patch.object(r.evaluation,'plots'), \
                     mock.patch.object(r,'verify_collection_seal',wraps=r.verify_collection_seal) as verification:
                    if mode=='input_changed_during_collection':
                        with self.assertRaises(RuntimeError): r.collect_complete(root,compatibility)
                        self.assertFalse((root/'completion_receipt.json').exists())
                    else:
                        try:
                            r.collect_complete(root,compatibility)
                        except RuntimeError as exc:
                            self.fail(f'real evaluator collect lost its validated mode {mode}: {exc}')
                        self.assertEqual(r.read_json(root/'completion_receipt.json')['collection_head'],git('rev-parse','HEAD'))
                        self.assertTrue((root/'reconstruction_metrics.csv').is_file())
                    self.assertEqual([call.args[2] for call in verification.call_args_list],[compatibility]*3)

    def test_compatibility_cannot_be_used_for_launch_or_dryrun(self):
        for mode in ([],['--run'],['--run','--collect']):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                result = subprocess.run([sys.executable,
                    str(ROOT/'scripts/run_flow4d_hybrid_matrix.py'),*mode,
                    '--collection-compatibility',str(Path(tmp)/'receipt.json'),
                    '--collection-compatibility-sha256','0'*64],text=True,capture_output=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('collection',result.stderr.lower())

    def test_compatibility_unavailable_to_prepare_eval(self):
        result = subprocess.run([sys.executable,
            str(ROOT/'scripts/run_flow4d_hybrid_matrix.py'),'--prepare-eval',
            'run','adapter','accepted','5','output','--collection-compatibility','receipt',
            '--collection-compatibility-sha256','0'*64],text=True,capture_output=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('collection compatibility unavailable',result.stderr)

    def test_collection_refuses_live_controller_lock_before_compatibility_or_links(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root/'controller.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                result = subprocess.run([sys.executable,
                    str(ROOT/'scripts/run_flow4d_hybrid_matrix.py'),'--collect','--root',str(root),
                    '--collection-compatibility',str(root/'missing-receipt'),
                    '--collection-compatibility-sha256','0'*64],text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('another hybrid controller owns',result.stderr)
            self.assertFalse((root/'evaluation').exists())

    def test_completion_receipt_keeps_original_seal_and_records_actual_head_and_created_links(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('source_seal.json','input_seal.json','matrix_summary.json'):
                (root/name).write_text('{}')
            original = (root/'source_seal.json').read_bytes()
            metadata = dict(collection_head='actual-docs-head',collection_compatibility={
                'path':'immutable-receipt','sha256':'receipt-pin','reviewed_commit':'reviewed-runtime'})
            def complete(root, compatibility, created):
                created.append(dict(path='missing-link',target='real-attempt/output'))
                return {},{}
            with mock.patch.object(r,'require_complete_matrix',side_effect=complete), \
                 mock.patch.object(r.evaluation,'collect'),mock.patch.object(r,'verify_inputs'), \
                 mock.patch.object(r,'verify_collection_seal',return_value=metadata):
                r.collect_complete(root,compatibility=('immutable-receipt','receipt-pin'))
            receipt = r.read_json(root/'completion_receipt.json')
            self.assertEqual(receipt['collection_head'],'actual-docs-head')
            self.assertEqual(receipt['collection_compatibility']['sha256'],'receipt-pin')
            self.assertEqual(receipt['created_evaluation_links'],[dict(path='missing-link',target='real-attempt/output')])
            self.assertEqual(receipt['source_seal_sha256'],r.digest(root/'source_seal.json'))
            self.assertEqual((root/'source_seal.json').read_bytes(),original)

    def test_compatibility_repairs_only_missing_links_after_all_stages_and_groups_close(self):
        r = self.controller()
        self.assertIn('compatibility',__import__('inspect').signature(r.require_complete_matrix).parameters)
        for blocked in ('stage','live','wrong_link','existing_file',None):
            with self.subTest(blocked=blocked),tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/'source_seal.json').write_text('{}'); (root/'input_seal.json').write_text('{}')
                attempts = [root/'a1',root/'a2']; [p.mkdir() for p in attempts]
                (attempts[1]/'output').mkdir()
                specs = [('scene','accepted','train'),('scene','accepted','selected_online_mixed')]
                links = [root/'evaluation/scene/accepted/training',root/'evaluation/scene/accepted/selected_online_mixed']
                if blocked in ('wrong_link','existing_file'):
                    links[1].parent.mkdir(parents=True)
                    if blocked=='wrong_link': links[1].symlink_to(root/'wrong')
                    else: links[1].write_text('existing')
                status = [(attempts[0],'complete'),(attempts[1],'invalid' if blocked=='stage' else 'complete')]
                created = []
                with mock.patch.object(r,'verify_collection_seal'),mock.patch.object(r,'verify_inputs'), \
                     mock.patch.object(r,'stage_specs',return_value=specs), \
                     mock.patch.object(r,'status_for',side_effect=status), \
                     mock.patch.object(r,'live_owned',return_value={1:['eval'] if blocked=='live' else []}):
                    if blocked:
                        with self.assertRaises(RuntimeError):
                            r.require_complete_matrix(root,compatibility=('receipt','hash'),created_links=created)
                        self.assertFalse(links[0].is_symlink())
                        self.assertEqual(created,[])
                    else:
                        r.require_complete_matrix(root,compatibility=('receipt','hash'),created_links=created)
                        self.assertEqual(len(created),2)
                        self.assertEqual(links[0].resolve(),attempts[0])
                        self.assertEqual(links[1].resolve(),attempts[1]/'output')

    def test_strict_collection_does_not_repair_missing_links(self):
        r = self.controller()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'source_seal.json').write_text('{"runtime":{"head":"fixture"}}'); (root/'input_seal.json').write_text('{}')
            with mock.patch.object(r,'verify_formal_seal'),mock.patch.object(r,'verify_inputs'), \
                 mock.patch.object(r,'stage_specs',return_value=[('scene','accepted','train')]), \
                 mock.patch.object(r,'status_for',return_value=(root/'attempt','complete')):
                with self.assertRaises(RuntimeError): r.require_complete_matrix(root)


if __name__ == '__main__':
    unittest.main()
