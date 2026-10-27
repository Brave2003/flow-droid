"""CPU-only regression tests for scale-free, explicitly associated evaluation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


def poses():
    result = np.repeat(np.eye(4)[None], 4, axis=0)
    result[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
    return result


class PairedEvaluationTests(unittest.TestCase):
    def test_mapping_evaluation_records_ate_or_an_explicit_unavailable_reason(self):
        from src.flow_droid.evaluation.run_report import mapping_trajectory
        report = mapping_trajectory([0, 2, 3], poses()[[0, 2, 3]], poses())
        self.assertLess(report['trajectory']['ate']['rmse_m'], 1e-12)
        self.assertIn('rendering', report['trajectory']['pose_provenance'])
        missing = mapping_trajectory([0, 2, 3], poses()[[0, 2, 3]], None)
        self.assertIsNone(missing['trajectory'])
        self.assertIn('ground truth', missing['trajectory_unavailable_reason'])
        short = mapping_trajectory([0, 1], poses()[:2], poses())
        self.assertIsNone(short['trajectory'])
        self.assertIn('three', short['trajectory_unavailable_reason'])

    def test_gauge_alignment_and_scale_error(self):
        from src.flow_droid.evaluation.trajectory import evaluate_poses
        gt = poses()
        gauge = np.eye(4)
        gauge[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        gauge[:3, 3] = [3, -2, 1]
        result = evaluate_poses([0, 1, 2, 3], gauge @ gt, gt)
        self.assertLess(result['ate']['rmse_m'], 1e-12)
        self.assertLess(result['rpe']['translation_rmse_m'], 1e-12)
        self.assertFalse(result['alignment']['scale_estimated'])
        scaled = gt.copy()
        scaled[:, :3, 3] *= 2
        self.assertGreater(evaluate_poses([0, 1, 2, 3], scaled, gt)['ate']['rmse_m'], .5)

    def test_association_uses_frame_ids_and_records_actual_rpe_intervals(self):
        from src.flow_droid.evaluation.trajectory import evaluate_poses
        gt = poses()
        result = evaluate_poses([0, 2, 3], gt[[0, 2, 3]], gt)
        self.assertEqual(result['matched_frame_ids'], [0, 2, 3])
        self.assertEqual(result['rpe']['frame_pairs'], [[0, 2], [2, 3]])
        self.assertEqual(len(result['frames']), 3)
        self.assertLess(result['ate']['rmse_m'], 1e-12)

    def test_rejects_ambiguous_invalid_or_too_short_trajectories(self):
        from src.flow_droid.evaluation.trajectory import evaluate_poses
        for ids in ([0, 0, 2, 3], [0, 1, 2, 9], [0, .5, 2, 3]):
            with self.assertRaises(ValueError):
                evaluate_poses(ids, poses(), poses())
        with self.assertRaises(ValueError):
            evaluate_poses([0, 1], poses()[:2], poses())
        invalid = poses()
        invalid[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            evaluate_poses([0, 1, 2, 3], invalid, poses())

    def test_original_flow4d_json_uses_embedded_ids_without_scale_fit(self):
        from src.flow_droid.evaluation.run_report import evaluate_flow4d_json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trj_final.json'
            path.write_text(json.dumps({'trj_id': [0, 2, 3],
                                        'trj_est': poses()[[0, 2, 3]].tolist(),
                                        'trj_gt': poses()[[0, 2, 3]].tolist()}))
            result = evaluate_flow4d_json(path)
            self.assertEqual(result['matched_frame_ids'], [0, 2, 3])
            self.assertLess(result['ate']['rmse_m'], 1e-12)

    def test_original_flow4d_reconstruction_is_retained_without_claiming_matched_frames(self):
        from src.flow_droid.evaluation.run_report import reconstruction_reports
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'psnr/after_opt'
            folder.mkdir(parents=True)
            (folder / 'final_result.json').write_text(json.dumps({'mean_psnr': 30., 'l1_depth': .02}))
            report = reconstruction_reports(directory, system='flow4d')
            self.assertEqual(report['after_refine']['metrics']['mean_psnr'], 30.)
            self.assertFalse(report['after_refine']['evaluation_frame_ids_verified'])

    def test_droid_report_separates_final_keyframes_and_offline_filled_poses(self):
        from src.flow_droid.evaluation.run_report import evaluate_droid_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / 'video.npz', timestamps=[0, 2, 3], poses=poses()[[0, 2, 3]])
            tum = np.array([[i, *p[:3, 3], 0, 0, 0, 1] for i, p in enumerate(poses())])
            np.savetxt(root / 'gt_poses.txt', tum)
            (root / 'traj').mkdir()
            np.savetxt(root / 'traj/est_poses_full.txt', tum)
            result = evaluate_droid_run(root)
            self.assertEqual(result['final_keyframes']['matched_frame_ids'], [0, 2, 3])
            self.assertEqual(result['offline_filled']['matched_frame_ids'], [0, 1, 2, 3])
            self.assertIsNone(result['causal_online'])
            self.assertEqual(result['final_keyframes']['alignment']['scale'], 1.)

    def test_missing_gt_reports_unavailable_instead_of_aborting_completed_run(self):
        from src.flow_droid.evaluation.run_report import evaluate_droid_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / 'video.npz', timestamps=[0, 1, 2, 3], poses=poses())
            result = evaluate_droid_run(root)
            self.assertIsNone(result['final_keyframes'])
            self.assertIn('ground truth', result['final_keyframes_unavailable_reason'])
            self.assertIn('final_keyframes', result['sources'])

    def test_truncated_gt_does_not_silently_remove_estimates(self):
        from src.flow_droid.evaluation.run_report import evaluate_droid_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / 'video.npz', timestamps=[0, 1, 2, 3, 4], poses=np.concatenate([poses(), poses()[:1]]))
            tum = [[i, *p[:3, 3], 0, 0, 0, 1] for i, p in enumerate(poses())]
            np.savetxt(root / 'gt_poses.txt', tum)
            result = evaluate_droid_run(root)
            self.assertIsNone(result['final_keyframes'])
            self.assertIn('no ground truth', result['final_keyframes_unavailable_reason'])

    def test_short_keyframe_subset_does_not_hide_full_trajectory(self):
        from src.flow_droid.evaluation.run_report import evaluate_droid_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / 'video.npz', timestamps=[0, 3], poses=poses()[[0, 3]])
            tum = [[i, *p[:3, 3], 0, 0, 0, 1] for i, p in enumerate(poses())]
            np.savetxt(root / 'gt_poses.txt', tum)
            (root / 'traj').mkdir()
            np.savetxt(root / 'traj/est_poses_full.txt', tum)
            result = evaluate_droid_run(root)
            self.assertIsNone(result['final_keyframes'])
            self.assertIn('three', result['final_keyframes_unavailable_reason'])
            self.assertEqual(result['offline_filled']['matched'], 4)


if __name__ == '__main__':
    unittest.main()
