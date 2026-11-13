#!/usr/bin/env python3
"""Queue fresh, fixed-camera mask-source replays; omit --run to print the plan."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('u_support', 'yolo', 'none')
METRICS = {'psnr': 'psnr_observed', 'ssim': 'ssim_observed', 'lpips': 'lpips_observed'}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(path):
    path = Path(path)
    if path.is_file():
        return file_hash(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    h = hashlib.sha256()
    for item in sorted(p for p in path.rglob('*') if p.is_file()
                       and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo')):
        h.update(str(item.relative_to(path)).encode() + b'\0' + file_hash(item).encode() + b'\n')
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def cache_complete(job, fingerprint):
    try:
        state = json.loads((job / 'status.json').read_text())
        return (state['state'] == 'complete' and state['fingerprint'] == fingerprint
                and bool(state['artifacts']) and all(
                    (job / name).is_file() and file_hash(job / name) == sha
                    for name, sha in state['artifacts'].items()))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def compare_reports(reports):
    if set(reports) != set(ARMS):
        raise ValueError('all three arms must complete')
    all_ids = None
    training = set()
    rows = {}
    for arm, report in reports.items():
        count = report['frame_count']
        ids = list(range(count))
        if report['pose_source'] != 'source' or report['evaluated_frame_ids'] != ids:
            raise ValueError('evaluation must cover all source frames in order')
        if all_ids is not None and all_ids != ids:
            raise ValueError('different evaluation frame sets')
        all_ids = ids
        nodes = report['training_frame_ids']
        if not nodes or len(nodes) != len(set(nodes)) or not set(nodes) <= set(ids):
            raise ValueError('invalid training frames')
        training.update(nodes)
        records = report['frames']
        if [r['frame_id'] for r in records] != ids:
            raise ValueError('missing, duplicate, or reordered evaluation frames')
        for row in records:
            if bool(row['training']) != (row['frame_id'] in nodes):
                raise ValueError('training frame flags do not match checkpoint')
            if any(row.get(key) is None or not math.isfinite(float(row[key])) for key in METRICS.values()):
                raise ValueError('PSNR, SSIM and LPIPS must all be available and finite')
        rows[arm] = records
    nontraining = sorted(set(all_ids) - training)
    if not nontraining:
        raise ValueError('no common nontraining frames')
    def means(records):
        return {label: sum(float(r[key]) for r in records) / len(records)
                for label, key in METRICS.items()}
    return {'evaluated_frame_ids': all_ids, 'common_nontraining_frame_ids': nontraining,
            'arms': {arm: {'all': means(records),
                           'nontraining': means([r for r in records if r['frame_id'] in nontraining])}
                     for arm, records in rows.items()}}


def equal_scene_means(scenes):
    result = {}
    for comparison in scenes.values():
        for arm, groups in comparison['arms'].items():
            for group, metrics in groups.items():
                if group not in ('all', 'nontraining'):
                    continue
                for metric, value in metrics.items():
                    result.setdefault(arm, {}).setdefault(group, {}).setdefault(metric, []).append(value)
    return {arm: {group: {metric: sum(vals) / len(vals) for metric, vals in metrics.items()}
                  for group, metrics in groups.items()} for arm, groups in result.items()}


def gpu_memory(gpu):
    result = subprocess.check_output(['nvidia-smi', '--id=' + str(gpu),
        '--query-gpu=memory.free,memory.used', '--format=csv,noheader,nounits'], text=True)
    free, used = result.strip().split(',')
    return int(free), int(used)


def execute(job, phase, command, gpu, minimum, interval, state):
    while True:
        free, used = gpu_memory(gpu)
        with (job / 'admission.jsonl').open('a') as out:
            out.write(json.dumps({'time': time.time(), 'phase': phase, 'gpu': gpu,
                                  'free_mib': free, 'used_mib': used, 'required_mib': minimum}) + '\n')
        if free >= minimum:
            break
        time.sleep(interval)
    started = time.time()
    record = {'command': command, 'gpu': gpu, 'started': started, 'state': 'running'}
    state['phases'][phase] = record
    save(job / 'status.json', state)
    peak = used
    with (job / (phase + '.log')).open('w') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        record['pid'] = process.pid
        save(job / 'status.json', state)
        while process.poll() is None:
            time.sleep(interval)
            try:
                peak = max(peak, gpu_memory(gpu)[1])
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        rc = process.returncode
    record.update(state='complete' if rc == 0 else 'failed', returncode=rc,
                  seconds=time.time() - started, peak_gpu_used_mib=peak,
                  peak_note='device-wide sampled usage; includes other processes')
    save(job / 'status.json', state)
    if rc:
        raise RuntimeError(f'{phase} exited {rc}; see {job / (phase + ".log")}')


def start_job(job, fingerprint):
    if cache_complete(job, fingerprint):
        return None
    if job.exists():
        raise RuntimeError(f'{job} exists but is incomplete or has mismatched hashes; choose a fresh output root')
    job.mkdir(parents=True)
    state = {'state': 'running', 'fingerprint': fingerprint, 'phases': {}, 'started': time.time()}
    save(job / 'status.json', state)
    return state


def finish_job(job, state, artifacts):
    state.update(state='complete', finished=time.time(),
                 artifacts={str(Path(p).relative_to(job)): file_hash(p) for p in artifacts})
    save(job / 'status.json', state)


def fail_job(job, state):
    state.update(state='failed', finished=time.time(), error=traceback.format_exc())
    save(job / 'status.json', state)


def source_fingerprint(source, weights, code_hash):
    cfg_path = source / 'cfg.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    data = cfg['data']
    folder = data['input_folder'].replace('ROOT_FOLDER_PLACEHOLDER', data.get('root_folder', ''))
    input_path = Path(folder).expanduser()
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    return {'source_cfg': file_hash(cfg_path), 'source_video': file_hash(source / 'video.npz'),
            'source_trajectory': file_hash(source / 'traj/est_poses_full.txt'),
            'source_mapping_metadata': file_hash(source / 'flow4d/final_refine_manifest.json'),
            'input': tree_hash(input_path), 'input_path': str(input_path.resolve()),
            'yolo_weights': file_hash(weights), 'code': code_hash}


def prepare(args, source, base, gpu, source_info):
    job = base / 'prepare'
    fp = digest({'source': source_info, 'smoke': args.smoke,
                 'smoke_observations': args.smoke_observations if args.smoke else None,
                 'schedule': [args.smoke_init_iterations, args.smoke_iterations, args.smoke_refine_iterations]
                 if args.smoke else [1050, 50, 4500]})
    state = start_job(job, fp)
    if state is None:
        return
    try:
        output = job / 'shared'
        command = [args.python, 'scripts/prepare_mask_source_inputs.py', '--source-run', str(source),
                   '--output', str(output), '--yolo-weights', str(args.yolo_weights), '--device', f'cuda:{gpu}']
        if args.smoke:
            command += ['--max-observations', str(args.smoke_observations)]
        execute(job, 'prepare', command, gpu, args.min_free_mib, args.poll_seconds, state)
        cfg = yaml.safe_load((output / 'cfg.yaml').read_text())
        options = cfg['mapping']['flow4d']
        options.update(observation_stride=0, pose_window=0, prebirth_pose_iterations=0,
                       geometric_pose_window=0, causal_pose_iterations=0, pose_feedback=False,
                       init_iterations=args.smoke_init_iterations if args.smoke else 1050,
                       iterations=args.smoke_iterations if args.smoke else 50,
                       refine_iterations=args.smoke_refine_iterations if args.smoke else 4500,
                       refine_isotropic_weight=0.0, sampling_seed=43, refine_seed=43,
                       nonrigid_evidence=True, temporal_motion_support=True)
        (job / 'replay_cfg.yaml').write_text(yaml.safe_dump(cfg, sort_keys=True))
        artifacts = [output / 'cfg.yaml', output / 'video.npz', output / 'manifest.json',
                     output / 'yolo_masks/manifest.json', job / 'replay_cfg.yaml']
        artifacts += sorted((output / 'yolo_masks').glob('*.npz'))
        manifest = json.loads((output / 'manifest.json').read_text())
        ids = manifest['frame_ids']
        if not ids or {p.stem for p in artifacts if p.suffix == '.npz' and p.parent.name == 'yolo_masks'} != {str(i) for i in ids}:
            raise ValueError('prepared masks do not match actual frame IDs')
        finish_job(job, state, artifacts)
    except BaseException:
        fail_job(job, state)
        raise


def run_arm(args, source, base, arm, gpu, source_info):
    prep = base / 'prepare'
    shared = prep / 'shared'
    prep_status = json.loads((prep / 'status.json').read_text())
    if not cache_complete(prep, prep_status['fingerprint']):
        raise ValueError('prepared inputs changed')
    fp = digest({'source': source_info, 'prepared': prep_status['artifacts'], 'arm': arm,
                 'smoke': args.smoke})
    job = base / arm
    state = start_job(job, fp)
    if state is None:
        return
    try:
        manifest = json.loads((shared / 'manifest.json').read_text())
        run = job / 'run'
        command = [args.python, 'scripts/replay_flow4d.py', '--config', str(prep / 'replay_cfg.yaml'),
                   '--video', str(shared / 'video.npz'), '--output', str(run), '--device', f'cuda:{gpu}',
                   '--seed', '43', '--refine-iterations', str(args.smoke_refine_iterations if args.smoke else 4500),
                   '--time-horizon-frames', str(manifest['time_horizon_frames']), '--pose-provenance',
                   str(source / 'traj/est_poses_full.txt'), '--mask-source', arm]
        if arm == 'yolo':
            command += ['--mask-cache', str(shared / 'yolo_masks')]
        execute(job, 'replay', command, gpu, args.min_free_mib, args.poll_seconds, state)
        replay = json.loads((run / 'replay_manifest.json').read_text())
        if replay['replayed_frame_ids'] != manifest['frame_ids']:
            raise ValueError('replayed frame IDs differ from common inputs')
        checkpoint = run / 'flow4d/flow4d_map.pt'
        before = run / 'flow4d/before_refine.pt'
        refinement = run / 'flow4d/after_refine/metrics.json'
        if not all(p.is_file() for p in (checkpoint, before, refinement)):
            raise ValueError('training or final refinement artifact missing')
        diagnostics = json.loads(refinement.read_text())
        if arm == 'none' and (diagnostics['dynamic_gaussians'] != 0 or diagnostics['static_gaussians'] <= 0):
            raise ValueError('no-mask arm must have only nonempty static gaussians')
        (run / 'traj').mkdir()
        shutil.copyfile(source / 'traj/est_poses_full.txt', run / 'traj/est_poses_full.txt')
        command = [args.python, 'scripts/evaluate_full_sequence.py', '--checkpoint', str(checkpoint),
                   '--source-run', str(run), '--output', str(job / 'evaluation'), '--device', f'cuda:{gpu}',
                   '--pose-source', 'source']
        execute(job, 'evaluate', command, gpu, args.min_free_mib, args.poll_seconds, state)
        metrics = job / 'evaluation/metrics.json'
        report = json.loads(metrics.read_text())
        if report['training_frame_ids'] != manifest['frame_ids']:
            raise ValueError('checkpoint training frames differ from prepared inputs')
        finish_job(job, state, [checkpoint, before, refinement, run / 'cfg.yaml',
                                run / 'traj/est_poses_full.txt', run / 'replay_manifest.json', metrics])
    except BaseException:
        fail_job(job, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--source-runs', type=Path, nargs='+', required=True)
    parser.add_argument('--yolo-weights', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-observations', type=int, default=3)
    parser.add_argument('--smoke-init-iterations', type=int, default=5)
    parser.add_argument('--smoke-iterations', type=int, default=2)
    parser.add_argument('--smoke-refine-iterations', type=int, default=5)
    parser.add_argument('--min-free-mib', type=int, default=20000)
    parser.add_argument('--poll-seconds', type=float, default=10)
    args = parser.parse_args()
    if (not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(g not in range(4) for g in args.gpus)
            or min(args.smoke_observations, args.smoke_init_iterations, args.smoke_iterations,
                   args.smoke_refine_iterations, args.min_free_mib) < 1 or args.poll_seconds <= 0):
        parser.error('GPUs must be unique authorized indices 0–3; budgets and polling must be positive')
    args.source_runs = [p.expanduser().resolve() for p in args.source_runs]
    args.yolo_weights = args.yolo_weights.expanduser().resolve()
    if '/' in args.python or args.python.startswith('~'):
        args.python = str(Path(args.python).expanduser().resolve())
    names = [p.name for p in args.source_runs]
    if len(set(names)) != len(names):
        parser.error('source run directory names must be unique')
    root = args.output_root.expanduser().resolve() / ('smoke' if args.smoke else 'scientific')
    plan = {'mode': 'smoke' if args.smoke else 'scientific', 'output': str(root),
            'source_runs': [str(p) for p in args.source_runs], 'arms': list(ARMS),
            'gpus': args.gpus, 'yolo_weights': str(args.yolo_weights),
            'seed': 43, 'schedule': [args.smoke_init_iterations, args.smoke_iterations, args.smoke_refine_iterations]
            if args.smoke else [1050, 50, 4500], 'min_free_mib': args.min_free_mib}
    if not args.run:
        print(json.dumps(plan, indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code_hash = digest({str(p.relative_to(ROOT)): tree_hash(p) for p in
                            [ROOT / 'src', ROOT / 'configs', ROOT / 'scripts/replay_flow4d.py',
                             ROOT / 'scripts/prepare_mask_source_inputs.py', ROOT / 'scripts/evaluate_full_sequence.py',
                             Path(__file__).resolve(), ROOT / 'pretrained/raft-things.pth']})
        infos = {s.name: source_fingerprint(s, args.yolo_weights, code_hash) for s in args.source_runs}
        save(root / 'plan.json', {**plan, 'source_hashes': infos})
        available = queue.Queue()
        for gpu in args.gpus:
            available.put(gpu)
        errors = {}
        def invoke(key, fn, *parameters):
            gpu = available.get()
            try:
                fn(args, *parameters, gpu, infos[parameters[0].name])
            except Exception:
                errors[key] = traceback.format_exc()
            finally:
                available.put(gpu)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = {pool.submit(invoke, s.name + '/prepare', prepare, s, root / s.name): s for s in args.source_runs}
            arm_futures = []
            for future in concurrent.futures.as_completed(futures):
                source = futures[future]
                if source.name + '/prepare' not in errors:
                    for arm in ARMS:
                        arm_futures.append(pool.submit(invoke, source.name + '/' + arm, run_arm,
                                                       source, root / source.name, arm))
            for future in concurrent.futures.as_completed(arm_futures):
                future.result()
        comparisons = {}
        for source in args.source_runs:
            if any(source.name + '/' + arm in errors for arm in ('prepare',) + ARMS):
                continue
            try:
                reports = {arm: json.loads((root / source.name / arm / 'evaluation/metrics.json').read_text())
                           for arm in ARMS}
                comparisons[source.name] = compare_reports(reports)
                for arm in ARMS:
                    job = root / source.name / arm
                    diagnostics = json.loads((job / 'run/flow4d/after_refine/metrics.json').read_text())
                    state = json.loads((job / 'status.json').read_text())
                    replay = json.loads((job / 'run/replay_manifest.json').read_text())
                    comparisons[source.name]['arms'][arm]['diagnostics'] = {
                        'static_gaussians': diagnostics['static_gaussians'],
                        'dynamic_gaussians': diagnostics['dynamic_gaussians'],
                        'replay_seconds': replay['seconds'],
                        'peak_torch_cuda_bytes': replay['peak_torch_cuda_bytes'],
                        'phases': state['phases'],
                    }
            except Exception:
                comparisons.pop(source.name, None)
                errors[source.name + '/comparison'] = traceback.format_exc()
        save(root / 'report.json', {'mode': plan['mode'], 'scenes': comparisons,
                                    'equal_scene_means': equal_scene_means(comparisons), 'errors': errors})
        return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
