import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('mask_study', Path(__file__).parents[1] / 'scripts/run_mask_source_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def report(nodes, values):
    return {'frame_count': 3, 'evaluated_frame_ids': [0, 1, 2], 'training_frame_ids': nodes,
            'pose_source': 'source', 'frames': [
                {'frame_id': i, 'training': i in nodes, 'psnr_observed': v,
                 'ssim_observed': v / 100, 'lpips_observed': v / 1000}
                for i, v in enumerate(values)]}


def test_comparison_uses_union_of_training_frames():
    result = study.compare_reports({'u_support': report([0], [10, 20, 30]),
                                    'yolo': report([1], [20, 30, 40]),
                                    'none': report([0], [30, 40, 50])})
    assert result['common_nontraining_frame_ids'] == [2]
    assert result['arms']['u_support']['all']['psnr'] == 20
    assert result['arms']['yolo']['nontraining']['psnr'] == 40


def test_comparison_rejects_missing_lpips_or_frame():
    broken = report([0], [10, 20, 30])
    broken['frames'][1]['lpips_observed'] = None
    with pytest.raises(ValueError):
        study.compare_reports({'u_support': broken, 'yolo': report([0], [1, 2, 3]),
                               'none': report([0], [1, 2, 3])})


def test_cache_requires_matching_fingerprint_and_outputs(tmp_path):
    job = tmp_path / 'job'
    job.mkdir()
    (job / 'status.json').write_text(json.dumps({'state': 'complete', 'fingerprint': 'one',
                                                 'artifacts': {'map.pt': 'bad'}}))
    (job / 'map.pt').write_bytes(b'map')
    assert not study.cache_complete(job, 'one')
    digest = study.file_hash(job / 'map.pt')
    (job / 'status.json').write_text(json.dumps({'state': 'complete', 'fingerprint': 'one',
                                                 'artifacts': {'map.pt': digest}}))
    assert study.cache_complete(job, 'one')
    assert not study.cache_complete(job, 'different')


def test_incomplete_existing_job_is_never_retried(tmp_path):
    job = tmp_path / 'job'
    state = study.start_job(job, 'fingerprint')
    state['state'] = 'failed'
    study.save(job / 'status.json', state)
    with pytest.raises(RuntimeError):
        study.start_job(job, 'fingerprint')
    assert json.loads((job / 'status.json').read_text())['state'] == 'failed'


def test_source_hash_resolves_dataset_placeholder(tmp_path):
    source = tmp_path / 'source'
    (source / 'traj').mkdir(parents=True)
    (source / 'flow4d').mkdir()
    dataset = tmp_path / 'datasets' / 'scene'
    dataset.mkdir(parents=True)
    (dataset / 'image').write_bytes(b'image')
    (source / 'cfg.yaml').write_text(
        f'data:\n  root_folder: {dataset.parent}\n  input_folder: ROOT_FOLDER_PLACEHOLDER/scene\n')
    (source / 'video.npz').write_bytes(b'video')
    (source / 'traj/est_poses_full.txt').write_text('poses')
    (source / 'flow4d/final_refine_manifest.json').write_text('{}')
    weights = tmp_path / 'weights'
    weights.write_bytes(b'weights')
    assert study.source_fingerprint(source, weights, 'code')['input_path'] == str(dataset)


def test_equal_scene_mean_not_frame_weighted():
    scenes = {'a': {'arms': {'u_support': {'all': {'psnr': 10}}}},
              'b': {'arms': {'u_support': {'all': {'psnr': 30}}}}}
    assert study.equal_scene_means(scenes)['u_support']['all']['psnr'] == 20
