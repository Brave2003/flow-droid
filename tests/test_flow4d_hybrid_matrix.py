"""Four-arm fairness and formal-admission regressions (CPU only)."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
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


if __name__ == '__main__':
    unittest.main()
