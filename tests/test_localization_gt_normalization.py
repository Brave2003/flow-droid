import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from src.flow_droid.evaluation.gt_normalization import normalize_gt
from scripts import evaluate_localization_matrix as evaluation
TREE=Path(__file__).resolve().parents[1]

class TestProtocol(unittest.TestCase):
    def test_real_box_gt_fixed_and_translation_exact(self):
        from src import config
        from src.utils.datasets import get_dataset
        from src.flow_droid.evaluation.trajectory import validate_poses
        cfg=config.load_config(str(TREE/'configs/flow_droid/suite_full/resolved/bonn_placing_nonobstructing_box2.yaml'))
        cfg['save_gt_poses']=False;reader=get_dataset(cfg,device='cpu',rectify_depth=True)
        original=np.array(reader.poses)
        with self.assertRaises(ValueError):validate_poses(original)
        gt,meta=normalize_gt(original)
        validate_poses(gt);self.assertTrue(np.array_equal(original[:,:3,3],gt[:,:3,3]))
        self.assertTrue(np.array_equal(original,np.array(reader.poses)))
        self.assertEqual(len(gt),677);self.assertEqual(len(meta['normalized_sha256']),64)
        self.assertEqual(meta['max_allowed_orthogonality_error'],1e-3)
    def test_gross_and_reflection_are_rejected(self):
        gross=np.eye(4)[None].copy();gross[0,0,0]=1.01
        with self.assertRaises(ValueError):normalize_gt(gross)
        reflected=np.eye(4)[None].copy();reflected[0,0,0]=-1
        with self.assertRaises(ValueError):normalize_gt(reflected)
    def test_uniform_all_three_scenes_and_no_mutation(self):
        from src import config
        from src.utils.datasets import get_dataset
        for scene,n in [('bonn_synchronous',332),('bonn_synchronous2',358),('bonn_placing_nonobstructing_box2',677)]:
            cfg=config.load_config(str(TREE/f'configs/flow_droid/suite_full/resolved/{scene}.yaml'))
            cfg['save_gt_poses']=False;r=get_dataset(cfg,device='cpu',rectify_depth=True)
            original=np.array(r.poses);norm,meta=normalize_gt(original)
            self.assertEqual(meta['frame_count'],n);self.assertTrue(np.array_equal(norm[:,:3,3],original[:,:3,3]))
            self.assertTrue(np.array_equal(original,np.array(r.poses)))
    def test_writer_preserves_source_causal_nodes_active_and_input_arrays(self):
        from src import config
        from src.utils import datasets
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';active=root/'active';folder=root/'input'
            (run/'traj').mkdir(parents=True);(run/'flow4d').mkdir();(active/'traj').mkdir(parents=True);folder.mkdir()
            positions=[(0,0,0),(1,0,0),(1,1,0),(2,1,0)]
            text=''.join(f'{i} {x} {y} {z} 0 0 0 1\n' for i,(x,y,z) in enumerate(positions))
            (run/'traj/est_poses_full.txt').write_text(text);(active/'traj/est_poses_full.txt').write_text(text)
            (run/'cfg.yaml').write_text('{}');(run/'flow4d/flow4d_map.pt').write_bytes(b'checkpoint')
            (folder/'rgb.txt').write_text(''.join(f'{i} rgb/{i}.png\n' for i in range(4)))
            (folder/'groundtruth.txt').write_text('test')
            rows=[]
            for i,xyz in enumerate(positions):
                c2w=np.eye(4);c2w[:3,3]=xyz
                rows.append({'frame_id':i,'status':'tracked_local' if i<3 else 'warmup',
                             'c2w':c2w.tolist() if i<3 else None})
            (run/'causal_trajectory.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            (active/'frame_audit.jsonl').write_text(''.join(json.dumps({'frame_id':i})+'\n' for i in range(4)))
            manifest={'status':'complete','frame_count':4,'input_checkpoint_sha256':evaluation.sha(run/'flow4d/flow4d_map.pt'),
                      'source_trajectory_sha256':evaluation.sha(run/'traj/est_poses_full.txt'),'source_config_sha256':evaluation.sha(run/'cfg.yaml'),
                      'trajectory_sha256':evaluation.sha(active/'traj/est_poses_full.txt'),
                      'frame_audit_sha256':evaluation.sha(active/'frame_audit.jsonl')}
            (active/'manifest.json').write_text(json.dumps(manifest))
            gt=np.repeat(np.eye(4)[None],4,axis=0)
            for i,xyz in enumerate(positions):gt[i,:3,3]=xyz
            gt[1,0,0]=1.0001;before=gt.copy()
            reader=type('Reader',(),{'poses':gt,'color_paths':[str(folder/f'rgb/{i}.png') for i in range(4)],
                                     '__len__':lambda self:4})()
            cameras={i:{'w2c':np.linalg.inv(np.array([[1,0,0,x],[0,1,0,y],[0,0,1,z],[0,0,0,1]])),
                        'source_w2c':np.linalg.inv(np.array([[1,0,0,x],[0,1,0,y],[0,0,1,z],[0,0,0,1]]))}
                     for i,(x,y,z) in enumerate(positions)}
            checkpoint={'kf_list':list(range(4)),'cameras':cameras}
            cfg={'scene':'synthetic','data':{'input_folder':str(folder)},'save_gt_poses':False}
            with mock.patch.object(config,'load_config',return_value=cfg),mock.patch.object(datasets,'get_dataset',return_value=reader), \
                 mock.patch.dict(evaluation.SCENES,{'synthetic':4}), mock.patch.object(evaluation,'load_checkpoint',return_value=checkpoint):
                evaluation.trajectory(run,root/'result.json',active)
            out=json.loads((root/'result.json').read_text())
            self.assertIn('source_filled_offline',out);self.assertIn('mapper_nodes',out)
            self.assertIn('active_final_map_offline_pose_only',out);self.assertEqual(out['causal_coverage']['warmup'],1);self.assertEqual(out['causal_online']['matched'],3)
            self.assertIn('SO(3)',out['source_filled_offline']['ground_truth_convention'])
            self.assertTrue(np.array_equal(gt,before))
            pins=out['adapter_pins'];self.assertEqual(pins['type'],'integrated_native')
            self.assertEqual(pins['adapter_sha256'],evaluation.sha(TREE/'src/flow_droid/evaluation/gt_normalization.py'))
            self.assertEqual(pins['wrapper_sha256'],evaluation.sha(TREE/'scripts/run_localization_four_matrix.py'))
            self.assertEqual(pins['evaluator_sha256'],evaluation.sha(TREE/'scripts/evaluate_localization_matrix.py'))
            with self.assertRaises(FileExistsError):evaluation.trajectory(run,root/'result.json',active)
            for key in ('input_checkpoint_sha256','source_trajectory_sha256','source_config_sha256'):
                bad=dict(manifest);bad[key]='wrong'
                (active/'manifest.json').write_text(json.dumps(bad))
                with mock.patch.object(config,'load_config',return_value=cfg),mock.patch.object(datasets,'get_dataset',return_value=reader), \
                     mock.patch.dict(evaluation.SCENES,{'synthetic':4}), mock.patch.object(evaluation,'load_checkpoint',return_value=checkpoint):
                    with self.assertRaisesRegex(ValueError,'active input'):evaluation.trajectory(run,root/'result2.json',active)
                self.assertFalse((root/'result2.json').exists())


if __name__=='__main__':unittest.main()
