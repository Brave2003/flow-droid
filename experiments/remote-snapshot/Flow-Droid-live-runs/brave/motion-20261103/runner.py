"""Serial, receipted native motion-support runs (rpy819, xyz1260) on target GPU3.

Source: sealed b5bc2b07ad53e655662cb9fdb9012c6a942f4e10 snapshot, config data paths adapted.
Never stops foreign processes; never reuses an existing attempt or output.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
CAMPAIGN = HOME / 'code/Flow-Droid-live-runs/brave/motion-20261103'
SNAP = HOME / 'code/Flow-Droid-live-runs/lishui/motion-source-b5bc2b0/src'
SEAL_PATH = HOME / 'code/Flow-Droid-live-runs/lishui/motion-source-b5bc2b0/seal.json'
SOURCE_TAR_SHA = 'f7710d7aaf59c5a7fc64fb1748fe45bd4db6cd2a0b357c128bf220c237973d40'
PY = str(HOME / '.local/share/flow-droid/env/bin/python')
GPU = 3
MIN_FREE_MIB = 20330
SCENES = {
    'rpy': {'scene': 'freiburg3_sitting_rpy', 'count': 819, 'size': 819},
    'xyz': {'scene': 'freiburg3_sitting_xyz', 'count': 1260, 'size': 1260},
}


def now():
    return time.time()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(payload, allow_nan=False) + '\n')


def nvidia(query):
    output = subprocess.check_output(
        ['nvidia-smi', '-i', str(GPU), f'--query-{query}', '--format=csv,noheader,nounits'],
        text=True).strip()
    return output


def gpu_state():
    free, used, util = [int(float(x)) for x in nvidia('gpu=memory.free,memory.used,utilization.gpu').split(',')]
    apps_raw = nvidia('compute-apps=pid,used_gpu_memory').strip()
    apps = []
    for line in apps_raw.splitlines():
        line = line.strip()
        if not line or line.lower().startswith('no running'):
            continue
        pid, mem = [x.strip() for x in line.split(',')]
        apps.append({'pid': int(pid), 'used_mib': int(float(mem))})
    return {'free_mib': free, 'used_mib': used, 'utilization': util, 'apps': apps,
            'checked_unix': now()}


def verify_source():
    receipt_path = CAMPAIGN / 'source_runtime_receipt.json'
    seal = json.loads(SEAL_PATH.read_text())
    if sha256(SEAL_PATH) != 'c24eb7a767c883ba2f5f22dc32645123f893bf259f6cc46151fa50457962c218':
        raise RuntimeError('source seal file hash mismatch')
    mismatches, missing, verified = [], [], 0
    for name, digest in seal['files'].items():
        path = SNAP / name
        if not path.is_file():
            missing.append(name)
            continue
        if sha256(path) != digest:
            mismatches.append(name)
            continue
        verified += 1
    if mismatches or missing:
        raise RuntimeError(f'source differs from seal: missing={missing[:5]} mismatch={mismatches[:5]}')
    return {'seal_sha256': sha256(SEAL_PATH), 'head': seal['head'],
            'source_tar_sha256': SOURCE_TAR_SHA,
            'verified_files': verified, 'missing': missing, 'mismatches': mismatches,
            'sealed_python': seal['python'], 'runtime_python': PY,
            'python_differs_from_seal': seal['python'] != PY}


def native_receipt():
    script = r'''
import hashlib, json, os, importlib.util, sys
import torch
records = {}
for name in ('diff_gaussian_rasterization._C', 'droid_backends', 'lietorch_backends', 'simple_knn._C'):
    spec = importlib.util.find_spec(name)
    path = spec.origin if spec is not None else None
    record = {'path': path}
    if path and os.path.isfile(path):
        with open(path, 'rb') as handle:
            record['sha256'] = hashlib.sha256(handle.read()).hexdigest()
    records[name] = record
print(json.dumps({'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                  'cudnn': torch.backends.cudnn.version(),
                  'gpu': torch.cuda.get_device_name(0),
                  'capability': list(torch.cuda.get_device_capability(0)),
                  'native': records}, allow_nan=False))
'''
    output = subprocess.check_output([PY, '-c', script], text=True, cwd=SNAP,
                                     env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(GPU)})
    return json.loads(output)


def effective_config(scene_key):
    script = r'''
import json, sys
sys.path.insert(0, '.')
from src import config
cfg = config.load_config(sys.argv[1])
cfg['save_gt_poses'] = False
keys = ('scene', 'dataset', 'setup_seed', 'stride', 'max_frames', 'device')
result = {key: cfg[key] for key in keys}
result['data'] = cfg['data']
result['flow4d'] = {k: cfg['mapping']['flow4d'][k] for k in (
    'nonrigid_evidence', 'temporal_motion_support', 'init_iterations', 'iterations',
    'refine_iterations', 'refine_isotropic_weight', 'sampling_seed', 'temporal_model',
    'isotropic_weight', 'refine_view_limit', 'view_limit', 'observation_stride')}
result['tracking'] = {k: cfg['tracking'][k] for k in (
    'causal_tracking', 'buffer', 'max_age', 'warmup', 'depth_prior')}
from src.utils.datasets import get_dataset
reader = get_dataset(cfg, device='cpu')
result['reader_length'] = len(reader)
print(json.dumps(result, allow_nan=False))
'''
    config_path = SNAP / 'configs/flow_droid/sitting_motion_20261103_target' / f'{SCENES[scene_key]["scene"]}.yaml'
    output = subprocess.check_output([PY, '-c', script, str(config_path)], text=True, cwd=SNAP)
    return json.loads(output)


def initial_receipt(scene_key):
    scene = SCENES[scene_key]
    receipt_path = CAMPAIGN / scene['scene'] / 'source_runtime_receipt.json'
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    source = verify_source()
    config_path = SNAP / 'configs/flow_droid/sitting_motion_20261103_target' / f'{scene["scene"]}.yaml'
    original = SNAP / 'configs/flow_droid/sitting_motion_20261103' / f'{scene["scene"]}.yaml'
    seal = json.loads(SEAL_PATH.read_text())
    dataset = Path(effective_config(scene_key)['data']['input_folder'])
    listing = {}
    for name in ('rgb.txt', 'depth.txt', 'groundtruth.txt'):
        listing[name] = sha256(dataset / name)
    receipt = {
        'scene': scene['scene'],
        'frame_count': scene['count'],
        'source': source,
        'config': {
            'adapted_path': str(config_path),
            'adapted_sha256': sha256(config_path),
            'original_path': str(original),
            'original_sha256': sha256(original),
            'sealed_sha256': seal['files'][f'configs/flow_droid/sitting_motion_20261103/{scene["scene"]}.yaml'],
            'path_only_changes': ['data.input_folder -> target dataset', 'data.output -> fresh campaign path'],
            'effective': effective_config(scene_key),
        },
        'dataset': {
            'folder': str(dataset),
            'listing_sha256': listing,
            'rgb_files': len(list(dataset.glob('rgb/*'))),
            'depth_files': len(list(dataset.glob('depth/*'))),
        },
        'runtime': {**native_receipt(), 'gpu_index': GPU},
        'weights': {
            'droid.pth': sha256(SNAP / 'pretrained/droid.pth'),
            'raft-things.pth': sha256(SNAP / 'pretrained/raft-things.pth'),
        },
        'sealed_native_reference': seal['native'],
        'native_matches_seal_exactly': False,
        'created_unix': now(),
    }
    write_json(receipt_path, receipt)
    return receipt


def attempt_state(attempt):
    path = attempt / 'worker_state.json'
    if path.exists():
        return json.loads(path.read_text())
    return {}


def next_attempt(base):
    base = Path(base)
    existing = sorted(int(path.name.split('-')[-1]) for path in base.glob('attempt-*'))
    return base / f'attempt-{(existing[-1] + 1) if existing else 1:03d}'


def same_process(pid, start):
    try:
        stat = Path(f'/proc/{int(pid)}/stat').read_text().split()
        if stat[2] == 'Z':
            return False
        if start is not None:
            return int(stat[21]) == int(start)
        return True
    except (OSError, ValueError, IndexError):
        return False


def process_start(pid):
    try:
        return int(Path(f'/proc/{int(pid)}/stat').read_text().split()[21])
    except (OSError, ValueError, IndexError):
        return None


def admission(stage, required=MIN_FREE_MIB, sleep_seconds=30):
    while True:
        state = gpu_state()
        owned = [entry for entry in state['apps']]
        record = {'stage': stage, 'gpu': GPU, 'required_free_mib': required, **state,
                  'admitted': state['free_mib'] >= required and not state['apps']}
        append_jsonl(CAMPAIGN / 'admission.jsonl', record)
        if record['admitted']:
            return state
        time.sleep(sleep_seconds)


def launch(command, attempt, kind, gpu=True, interval=10):
    attempt = Path(attempt)
    if attempt.exists():
        raise RuntimeError(f'attempt already exists: {attempt}')
    attempt.mkdir(parents=True)
    before = admission(str(attempt))
    verify_source()
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(GPU) if gpu else ''
    env['http_proxy'] = env['https_proxy'] = 'http://127.0.0.1:9'
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env.pop('PYTHONPATH', None)
    if kind in ('own_source', 'accepted_source'):
        env['PYTHONPATH'] = str(CAMPAIGN / 'compat')
    job = {'command': command, 'kind': kind, 'gpu': GPU if gpu else None,
           'cwd': str(SNAP), 'admission': before, 'sample_seconds': interval,
           'offline_cache_env': {'http_proxy': 'http://127.0.0.1:9',
                                 'https_proxy': 'http://127.0.0.1:9',
                                 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}}
    if kind in ('own_source', 'accepted_source'):
        job['torch_load_default_shim'] = str(CAMPAIGN / 'compat/sitecustomize.py')
    write_json(attempt / 'job.json', job)
    log_path = attempt / 'worker.log'
    started = now()
    handle = log_path.open('wb')
    try:
        process = subprocess.Popen(command, cwd=str(SNAP), env=env,
                                   stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        handle.close()
    launch_record = {'supervisor_pid': process.pid,
                     'supervisor_start': process_start(process.pid),
                     'gpu': job['gpu'], 'started_unix': started}
    write_json(attempt / 'launch.json', launch_record)
    write_json(attempt / 'worker_state.json', {**launch_record, 'status': 'running', 'kind': kind})
    samples = 0
    while process.poll() is None:
        state = gpu_state()
        fields = {'t': now(), 'gpu': state, 'log_bytes': log_path.stat().st_size}
        append_jsonl(attempt / 'nvml.jsonl', fields)
        samples += 1
        time.sleep(interval)
    rc = process.poll()
    finished = now()
    write_json(attempt / 'worker.rc', rc)
    samples_rows = [json.loads(line) for line in (attempt / 'nvml.jsonl').read_text().splitlines()] \
        if (attempt / 'nvml.jsonl').exists() else []
    peak = max((row['gpu']['used_mib'] for row in samples_rows), default=None)
    supervisor_pgid = process.pid

    def foreign(row):
        result = []
        for app in row['gpu']['apps']:
            try:
                pgrp = int(Path(f'/proc/{app["pid"]}/stat').read_text().split()[4])
            except (OSError, ValueError, IndexError):
                continue
            if pgrp != supervisor_pgid:
                result.append(app['pid'])
        return sorted(set(result))

    foreign_pids = sorted({pid for row in samples_rows for pid in foreign(row)})
    state = {'status': 'complete' if rc == 0 else 'failed', 'returncode': rc,
             'kind': kind, 'gpu': job['gpu'], 'started_unix': started,
             'finished_unix': finished, 'seconds': finished - started,
             'peak_gpu_used_mib': peak, 'samples': samples,
             'foreign_gpu_pids': foreign_pids,
             'command': command, 'admission': before}
    write_json(attempt / 'worker_state.json', state)
    return state


def validate_run(run, frame_count, iterations=4500):
    import numpy as np
    run = Path(run)
    try:
        ids = np.loadtxt(run / 'traj/est_poses_full.txt', ndmin=2)
        gt = np.loadtxt(run / 'gt_poses.txt', ndmin=2)
        manifest = json.loads((run / 'flow4d/final_refine_manifest.json').read_text())
        metadata = json.loads((run / 'causal_metadata.json').read_text())
        journal = [json.loads(line) for line in (run / 'causal_trajectory.jsonl').read_text().splitlines()]
        return (ids.shape == (frame_count, 8) and np.isfinite(ids).all()
                and sorted(ids[:, 0].tolist()) == list(range(frame_count))
                and gt.shape == (frame_count, 8) and np.isfinite(gt).all()
                and len(journal) == frame_count
                and [row['frame_id'] for row in journal] == list(range(frame_count))
                and metadata.get('status') == 'complete'
                and manifest['status'] == 'complete' and manifest['iterations'] == iterations
                and (run / 'cfg.yaml').is_file() and (run / 'flow4d/flow4d_map.pt').is_file()
                and not (run / 'tracking_child_error.txt').exists()
                and not (run / 'mapping_child_error.txt').exists()), {
                    'ids_shape': list(ids.shape) if ids.ndim == 2 else str(ids.shape),
                    'gt_shape': list(gt.shape) if gt.ndim == 2 else str(gt.shape),
                    'journal': len(journal), 'metadata': metadata.get('status'),
                    'manifest': {k: manifest.get(k) for k in ('status', 'iterations')}}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, {'error': repr(exc)}


def validate_metrics(path, count):
    payload = json.loads(Path(path).read_text())
    ids = [row['frame_id'] for row in payload['frames']]
    if sorted(ids) != list(range(count)) or len(set(ids)) != count:
        raise RuntimeError(f'incomplete evaluation {path}')
    if any(row.get('lpips_observed') is None for row in payload['frames']):
        raise RuntimeError(f'LPIPS missing in {path}')
    if payload['frame_count'] != count:
        raise RuntimeError(f'frame_count mismatch {path}')
    return payload


def selection(payload, ids):
    keys = ('psnr_raw', 'psnr_observed', 'psnr_raw_full', 'psnr_observed_full',
            'ssim_raw', 'ssim_observed', 'depth_l1_raw', 'depth_l1_expected',
            'opacity_mean_full', 'opacity_mean_valid_depth', 'opacity_ge_0_5',
            'lpips_raw', 'lpips_observed')
    rows = [row for row in payload['frames'] if row['frame_id'] in ids]
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


def run_scene(scene_key, stages):
    import numpy as np
    scene = SCENES[scene_key]
    name = scene['scene']
    root = CAMPAIGN / name
    count = scene['count']
    receipt = initial_receipt(scene_key)
    state_path = root / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'scene': name, 'stages': {}}
    recorded = state.get('train_attempt')
    run = Path(recorded) / 'run' / name if recorded else None
    config = SNAP / 'configs/flow_droid/sitting_motion_20261103_target' / f'{name}.yaml'

    if 'train' in stages:
        ok, detail = validate_run(run, count) if run is not None else (False, {'error': 'no attempt'})
        if ok:
            state['stages']['train'] = {'status': 'complete', 'reused_existing': True,
                                        'detail': detail,
                                        'worker_state': attempt_state(run.parent.parent)}
        else:
            failed = list(state.get('failed_train_attempts', []))
            if recorded and recorded not in failed:
                failed.append(recorded)
            attempt = next_attempt(root / 'train')
            state['failed_train_attempts'] = failed
            state['train_attempt'] = str(attempt)
            write_json(state_path, state)
            worker = launch([PY, 'run.py', '--config', str(config), '--seed', '43',
                             '--output', str(attempt / 'run')],
                            attempt, 'train')
            run = attempt / 'run' / name
            ok, detail = validate_run(run, count)
            state['stages']['train'] = {'status': 'complete' if ok else 'failed',
                                        'worker_state': worker, 'detail': detail}
            write_json(state_path, state)
            if not ok or worker['returncode'] != 0:
                raise RuntimeError(f'training failed rc={worker["returncode"]} detail={detail}')

    if 'tracking' in stages:
        tracking = root / 'tracking_metrics.json'
        if not tracking.exists():
            attempt = root / 'jobs/tracking/attempt-001'
            if attempt.exists():
                raise RuntimeError(f'tracking attempt exists without metrics: {attempt}')
            attempt.mkdir(parents=True)
            log = attempt / 'worker.log'
            command = [PY, 'scripts/evaluate_run.py', '--run-dir', str(run), '--output', str(tracking)]
            started = now()
            with log.open('wb') as handle:
                rc = subprocess.run(command, cwd=str(SNAP), stdin=subprocess.DEVNULL,
                                    stdout=handle, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
                                         'PYTHONPATH': str(CAMPAIGN / 'compat')}).returncode
            write_json(attempt / 'job.json', {'command': command, 'kind': 'tracking_cpu',
                                              'gpu': None, 'cwd': str(SNAP)})
            write_json(attempt / 'worker_state.json', {'status': 'complete' if rc == 0 else 'failed',
                                                       'returncode': rc, 'seconds': now() - started,
                                                       'command': command})
            write_json(attempt / 'worker.rc', rc)
            if rc != 0:
                raise RuntimeError(f'tracking evaluation rc={rc}')
        state['stages']['tracking'] = {'status': 'complete', 'metrics': str(tracking),
                                       'sha256': sha256(tracking)}
        write_json(state_path, state)

    for stage, eval_name in (('own_source', 'own_source'), ('accepted_source', 'accepted_source')):
        if stage not in stages:
            continue
        output = root / eval_name
        metrics = output / 'metrics.json'
        if not metrics.exists():
            source_run = run if stage == 'own_source' else root / 'accepted_run'
            attempt = next_attempt(root / 'jobs' / stage)
            worker = launch([PY, 'scripts/evaluate_full_sequence.py',
                             '--checkpoint', str(run / 'flow4d/flow4d_map.pt'),
                             '--source-run', str(source_run), '--output', str(output),
                             '--device', 'cuda:0', '--pose-source', 'source'],
                            attempt, stage)
            if worker['returncode'] != 0:
                raise RuntimeError(f'{stage} evaluation rc={worker["returncode"]}')
        else:
            attempt = Path(state['stages'][stage]['attempt']) if state['stages'].get(stage, {}).get('attempt') else None
        payload = validate_metrics(metrics, count)
        state['stages'][stage] = {'status': 'complete', 'metrics': str(metrics),
                                  'sha256': sha256(metrics),
                                  'pose_source': payload['pose_source'],
                                  'nontraining_count': len(payload['nontraining_frame_ids']),
                                  'training_count': len(payload['training_frame_ids']),
                                  'attempt': str(attempt) if attempt else None,
                                  'worker_state': attempt_state(attempt) if attempt else None}
        write_json(state_path, state)

    if 'compare' in stages:
        candidate = validate_metrics(root / 'own_source/metrics.json', count)
        controlled = validate_metrics(root / 'accepted_source/metrics.json', count)
        accepted = validate_metrics(CAMPAIGN / 'baseline' / name / 'own_source/metrics.json', count)
        own = np.loadtxt(run / 'traj/est_poses_full.txt', ndmin=2)
        ref = np.loadtxt(root / 'accepted_run/traj/est_poses_full.txt', ndmin=2)
        equivalent = bool(np.array_equal(own[:, 0], ref[:, 0])
                          and np.allclose(own[:, 1:], ref[:, 1:], atol=1e-6, rtol=1e-6))
        union = set(candidate['training_frame_ids']) | set(accepted['training_frame_ids'])
        common = [frame for frame in range(count) if frame not in union]
        if not common:
            raise RuntimeError('empty common nontraining set')
        common_set = set(common)
        report = {
            'scene': name, 'frame_count': count,
            'common_nontraining_frame_ids': common,
            'candidate_common_nontraining': selection(candidate, common_set),
            'candidate_archived_source_common_nontraining': selection(controlled, common_set),
            'accepted_common_nontraining': selection(accepted, common_set),
            'candidate_all': selection(candidate, set(range(count))),
            'candidate_archived_source_all': selection(controlled, set(range(count))),
            'accepted_all': selection(accepted, set(range(count))),
            'candidate_nontraining': selection(candidate, set(candidate['nontraining_frame_ids'])),
            'accepted_nontraining': selection(accepted, set(accepted['nontraining_frame_ids'])),
            'candidate_training_frame_ids': candidate['training_frame_ids'],
            'accepted_training_frame_ids': accepted['training_frame_ids'],
            'candidate_pose_source': candidate['pose_source'],
            'accepted_pose_source': accepted['pose_source'],
            'source_poses_equivalent_atol_rtol_1e-6': equivalent,
            'source_pose_max_abs_difference': float(np.max(np.abs(own[:, 1:] - ref[:, 1:])))
            if own.shape == ref.shape else None,
            'trajectory_sha256': sha256(run / 'traj/est_poses_full.txt'),
            'accepted_trajectory_sha256': sha256(root / 'accepted_run/traj/est_poses_full.txt'),
            'checkpoint_sha256': sha256(run / 'flow4d/flow4d_map.pt'),
            'accepted_checkpoint_sha256': json.loads(
                (CAMPAIGN / 'baseline' / name / 'own_source/metrics.json').read_text())['hashes']['checkpoint'],
            'eval_hashes': {'candidate': candidate['hashes'], 'controlled': controlled['hashes'],
                            'accepted': accepted['hashes']},
            'accepted_archived_worker_state': json.loads(
                (CAMPAIGN / 'baseline' / name / 'own_source/worker_state.json').read_text()),
            'interpretation': 'nonrigid evidence plus temporal support package, not isolated temporal effect',
        }
        write_json(root / 'comparison.json', report)
        tracking = json.loads((root / 'tracking_metrics.json').read_text())
        scopes = tracking.get('tracking', tracking)

        def ate(scope):
            payload = scopes.get(scope) or {}
            return {'matched': payload.get('matched'), 'ate': payload.get('ate'),
                    'rpe_rmse_m': (payload.get('rpe') or {}).get('translation_rmse_m'),
                    'rpe_rmse_deg': (payload.get('rpe') or {}).get('rotation_rmse_deg')}

        reference_path = CAMPAIGN / 'baseline' / name / 'train/trajectory_report.json'
        reference = json.loads(reference_path.read_text()).get('scopes', {})
        summary = {
            'scene': name, 'frame_count': count,
            'train': state['stages'].get('train', {}).get('worker_state'),
            'validation': state['stages'].get('train', {}).get('detail'),
            'tracking': {
                'causal_online': ate('causal_online'),
                'offline_on_causal_frames': ate('offline_on_causal_frames'),
                'offline_filled': ate('offline_filled'),
                'final_keyframes': ate('final_keyframes'),
                'causal_coverage': scopes.get('causal_coverage'),
            },
            'accepted_tracking': {
                'causal_online': (reference.get('causal_online') or {}).get('ate'),
                'causal_online_nontraining': (reference.get('causal_online_nontraining') or {}).get('ate'),
                'filled_offline': (reference.get('filled_offline') or {}).get('ate'),
                'source': str(reference_path),
            },
            'common_nontraining_count': len(common),
            'candidate': {
                'all': report['candidate_all'],
                'nontraining': report['candidate_nontraining'],
                'common_nontraining': report['candidate_common_nontraining'],
                'archived_source_common_nontraining': report['candidate_archived_source_common_nontraining'],
            },
            'accepted': {
                'all': report['accepted_all'],
                'nontraining': report['accepted_nontraining'],
                'common_nontraining': report['accepted_common_nontraining'],
            },
            'source_poses_equivalent_atol_rtol_1e-6': equivalent,
            'comparison': str(root / 'comparison.json'),
        }
        write_json(root / 'summary.json', summary)
        state['stages']['compare'] = {'status': 'complete', 'summary': str(root / 'summary.json')}
        write_json(state_path, state)
    return state


def main():
    global GPU
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', choices=sorted(SCENES), required=True)
    parser.add_argument('--gpu', type=int, default=3)
    parser.add_argument('--stages', default='train,tracking,own_source,accepted_source,compare')
    args = parser.parse_args()
    GPU = args.gpu
    stages = [item for item in args.stages.split(',') if item]
    print(json.dumps(run_scene(args.scene, stages), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
