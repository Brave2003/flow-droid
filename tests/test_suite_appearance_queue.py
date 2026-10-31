import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location('suite_queue', Path(__file__).resolve().parents[1] / 'scripts/suite_appearance_queue.py')
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


class QueueSimulation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'scene'
        (self.source / 'flow4d').mkdir(parents=True)
        (self.source / 'traj').mkdir()
        (self.source / 'flow4d/before_refine.pt').write_bytes(b'online')
        (self.source / 'traj/est_poses_full.txt').write_bytes(b'poses')
        (self.source / 'cfg.yaml').write_bytes(b'config')
        self.refine = self.source / 'refine_4500_iso0'
        (self.refine / 'flow4d').mkdir(parents=True)
        (self.refine / 'flow4d/flow4d_map.pt').write_bytes(b'refined')
        self.evaluation = self.refine / 'evaluation'
        self.evaluation.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write_complete(self):
        report = {'system': 'flow-droid', 'tracking': {'sources': {'offline_filled': {
            'sha256': queue.digest(self.source / 'traj/est_poses_full.txt')}}}}
        (self.source / 'paired_evaluation.json').write_text(json.dumps(report))
        manifest = {'additional_refinement_iterations': 4500, 'keyframes_only': False,
                    'effective_options': {'isotropic_weight': 0, 'refine_view_limit': 0},
                    'checkpoint': {'sha256': queue.digest(self.source / 'flow4d/before_refine.pt')},
                    'source_config': {'sha256': queue.digest(self.source / 'cfg.yaml')}}
        (self.refine / 'refine_manifest.json').write_text(json.dumps(manifest))
        metrics = {'frame_count': 2, 'evaluated_frame_ids': [0, 1],
                   'frames': [{'frame_id': 0}, {'frame_id': 1}], 'mean_all': {'psnr_raw': 1},
                   'protocol': 'all input frames', 'pose_source': 'source',
                   'hashes': {'checkpoint': queue.digest(self.refine / 'flow4d/flow4d_map.pt'),
                              'effective_config': queue.digest(self.source / 'cfg.yaml'),
                              'trajectory': queue.digest(self.source / 'traj/est_poses_full.txt')}}
        (self.evaluation / 'metrics.json').write_text(json.dumps(metrics))

    def test_verified_sequence_and_corruption(self):
        self.write_complete()
        self.assertTrue(queue.online_complete(self.source))
        self.assertTrue(queue.refine_complete(self.source, self.refine))
        self.assertTrue(queue.evaluation_complete(self.source, self.refine, self.evaluation))
        (self.source / 'cfg.yaml').write_text('changed')
        self.assertFalse(queue.refine_complete(self.source, self.refine))
        self.assertFalse(queue.evaluation_complete(self.source, self.refine, self.evaluation))

    def test_online_completion_accepts_expected_config_path_or_mapping(self):
        self.write_complete()
        config = {'data': {'input_folder': '/data/scene', 'output': 'retry'}, 'scene': 'scene'}
        (self.source / 'cfg.yaml').write_text('data:\n  input_folder: /data/scene\n  output: first\nscene: scene\n')
        expected_path = self.root / 'expected.yaml'
        expected_path.write_text('data:\n  input_folder: /data/scene\n  output: canonical\nscene: scene\n')
        self.assertTrue(queue.online_complete(self.source, expected_path))
        self.assertTrue(queue.online_complete(self.source, config))
        config['scene'] = 'other'
        self.assertFalse(queue.online_complete(self.source, config))

    def test_partial_and_wrong_protocol_are_never_complete(self):
        self.write_complete()
        path = self.evaluation / 'metrics.json'
        report = json.loads(path.read_text())
        report['evaluated_frame_ids'] = [0]
        path.write_text(json.dumps(report))
        self.assertFalse(queue.evaluation_complete(self.source, self.refine, self.evaluation))
        (self.refine / 'refine_manifest.json').write_text('{')
        self.assertFalse(queue.refine_complete(self.source, self.refine))

    def test_gpu_capacity_gap_and_exclusivity_all_stages(self):
        a = {'gpu': 'gpu1', 'scene': 'a'}
        b = {'gpu': 'gpu1', 'scene': 'b'}
        walk = {'gpu': 'gpu3', 'scene': queue.EXCLUSIVE, 'stage': 'evaluate'}
        self.assertFalse(queue.capacity('gpu1', 'c', [a, b], {}, 100))
        self.assertFalse(queue.capacity('gpu1', 'c', [a], {'gpu1': 100}, 159.9))
        self.assertTrue(queue.capacity('gpu1', 'c', [a], {'gpu1': 100}, 160))
        self.assertFalse(queue.capacity('gpu3', 'other', [walk], {}, 100))
        self.assertFalse(queue.capacity('gpu3', queue.EXCLUSIVE, [{'gpu': 'gpu3', 'scene': 'other'}], {}, 100))
        self.assertTrue(queue.capacity('gpu3', queue.EXCLUSIVE, [], {}, 100))

    def test_pid_reuse_and_command_change_fail_identity(self):
        record = {'pid': 10, 'start': 50, 'cmd': ['python', 'run.py'], 'pgid': 10}
        with mock.patch.object(queue, 'identity', return_value={**record, 'start': 51}):
            self.assertFalse(queue.same_process(record))
        with mock.patch.object(queue, 'identity', return_value={**record, 'cmd': ['other']}):
            self.assertFalse(queue.same_process(record))
        with mock.patch.object(queue, 'identity', return_value=record):
            self.assertTrue(queue.same_process(record))

    def test_current_process_identity_and_atomic_state(self):
        p = queue.identity(os.getpid())
        self.assertTrue(queue.same_process(p))
        path = self.root / 'state.json'
        queue.atomic_json(path, {'version': 1})
        queue.atomic_json(path, {'version': 2})
        self.assertEqual(queue.read_json(path), {'version': 2})
        self.assertFalse(path.with_name('state.json.tmp').exists())

    def test_refine_and_evaluate_command_contract(self):
        item = {'config': 'config.yaml', 'refine': str(self.refine)}
        refine = queue.command(item, 'refine', self.source, self.refine)
        self.assertEqual(queue.option(refine, '--iterations'), '4500')
        self.assertEqual(queue.option(refine, '--isotropic-weight'), '0')
        self.assertEqual(queue.option(refine, '--view-limit'), '0')
        evaluate = queue.command(item, 'evaluate', self.source, self.evaluation)
        self.assertEqual(queue.option(evaluate, '--pose-source'), 'source')
        self.assertNotIn('--frame-ids', evaluate)

    def test_full_queue_nonblocking_simulation_and_reaping(self):
        items = []
        for i in range(14):
            scene = queue.EXCLUSIVE if i == 7 else f'scene{i}'
            items.append({'scene': scene, 'gpu': 'gpu1' if i < 7 else 'gpu3',
                          'seed': 43, 'max_frames': -1, 'fixed_refine_iterations': 4500,
                          'fixed_refine_isotropic_weight': 0, 'config': f'{scene}.yaml',
                          'output': f'outputs/{scene}'})
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'sequences': items}))
        completed = set()
        launched = []
        children = {}
        clock = [100.0]

        class Child:
            def __init__(self, cmd, **kwargs):
                self.pid = 10000 + len(launched)
                self.cmd = cmd
                self.stage = ('run' if 'run.py' in cmd else
                              'refine' if 'scripts/refine_flow4d.py' in cmd else 'evaluate')
                target = Path(queue.option(cmd, '--output'))
                source = target / target.name if self.stage == 'run' else Path(queue.option(cmd, '--source-run'))
                if self.stage == 'run':
                    source = target / Path(queue.option(cmd, '--config')).stem
                self.source = str(source)
                self.done = False
                self.waited = False
                self.oom = self.pid == 10000
                if self.oom:
                    kwargs['stdout'].write('CUDA out of memory\n')
                    kwargs['stdout'].flush()
                children[self.pid] = self
                launched.append((self.stage, kwargs['env']['CUDA_VISIBLE_DEVICES'], self.source))

            def poll(self):
                self.done = True
                if not self.oom:
                    completed.add((self.source, self.stage))
                return 1 if self.oom else 0

            def wait(self):
                self.waited = True
                return 0

        def identity(pid):
            child = children.get(pid)
            if child and not child.done:
                return {'pid': pid, 'start': pid, 'cmd': child.cmd, 'pgid': pid}
            return None

        def tick():
            clock[0] += 60
            return clock[0]

        with mock.patch.multiple(queue, ROOT=self.root, MANIFEST=manifest,
                                 QUEUE=self.root / 'queue'), \
             mock.patch.object(queue, 'processes', return_value=[]), \
             mock.patch.object(queue, 'identity', side_effect=identity), \
             mock.patch.object(queue.subprocess, 'Popen', side_effect=Child), \
             mock.patch.object(queue.time, 'time', side_effect=tick), \
             mock.patch.object(queue.time, 'sleep'), \
             mock.patch.object(queue, 'online_complete', side_effect=lambda s, c: (str(s), 'run') in completed), \
             mock.patch.object(queue, 'refine_complete', side_effect=lambda s, r: (str(s), 'refine') in completed), \
             mock.patch.object(queue, 'evaluation_complete', side_effect=lambda s, r, e: (str(s), 'evaluate') in completed):
            queue.main()
        self.assertEqual(len(launched), 43)
        self.assertTrue(all(child.waited for child in children.values()))
        state = queue.read_json(self.root / 'queue/state.json')
        self.assertTrue(all(job['stage'] == 'done' for job in state['jobs'].values()))
        self.assertEqual(state['jobs']['scene0']['retries'], 1)
        self.assertEqual(state['jobs']['scene0']['history'][0]['reason'], 'out of memory')
        self.assertIn('/attempts/scene0/run_1/', state['jobs']['scene0']['source'])
        for item in items:
            source = state['jobs'][item['scene']]['source']
            self.assertEqual([stage for stage, gpu, s in launched if s == source],
                             ['run', 'refine', 'evaluate'])


if __name__ == '__main__':
    unittest.main()
