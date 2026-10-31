"""Matched Sync2 temporal/pose experiment; --run is required to start GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = 'configs/flow_droid/temporal_pose_20261031/'
ARMS = ('gmm_pose0', 'gmm_pose15', 'fourier_pose0', 'fourier_pose15')
GPUS = {'gmm_pose0': 2, 'gmm_pose15': 2, 'fourier_pose0': 3, 'fourier_pose15': 3}
SCENE = 'bonn_synchronous2'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def source_hashes():
    paths = [Path('run.py'), *Path(ROOT / 'src').rglob('*.py'),
             *Path(ROOT / 'scripts').glob('*.py'),
             *Path(ROOT / 'configs').rglob('*.yaml')]
    return {str(p.relative_to(ROOT) if p.is_absolute() else p):
            hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    output = args.output_root.resolve()
    smoke = [('smoke_gmm', 2), ('smoke_fourier_pose', 3)]
    plan = dict(source_commit=git('rev-parse', 'HEAD'), root=str(ROOT),
                output=str(output), smoke=smoke,
                arms=[dict(name=a, gpu=GPUS[a], config=CONFIG + a + '.yaml') for a in ARMS],
                max_jobs_per_gpu=2, online='1050/50', final_refine='4500/iso0',
                seed=43, scene=SCENE, full_frames=358)
    if not args.run:
        print(json.dumps(plan, indent=2))
        return
    if git('status', '--porcelain'):
        raise RuntimeError('commit the complete unified execution source before starting')
    if 'flow-droid' not in sys.executable or 'flow4d-droidw' in sys.executable:
        raise RuntimeError('run with the dedicated flow-droid Python')
    output.mkdir(parents=True, exist_ok=False)
    plan['source_hashes'] = source_hashes()
    (output / 'experiment.json').write_text(json.dumps(plan, indent=2) + '\n')
    state = dict(status='running', jobs={}, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    guard = threading.RLock()
    slots = {gpu: threading.Semaphore(2) for gpu in (2, 3)}
    starts = {gpu: threading.Lock() for gpu in (2, 3)}
    last_start = {gpu: 0. for gpu in (2, 3)}
    stop = threading.Event()
    processes = {}

    def save_state():
        with guard:
            tmp = output / 'state.json.tmp'
            tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
            tmp.replace(output / 'state.json')

    def cleanup():
        stop.set()
        with guard:
            owned = list(processes.values())
        # A dead leader may still have live tracker/mapper children. Retain
        # failed groups in the registry and signal their PGIDs unconditionally.
        for process in owned:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 15
        for process in owned:
            while time.monotonic() < deadline:
                process.poll()
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(.1)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def interrupted(signum, frame):
        cleanup()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def free_memory(gpu):
        value = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
            '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
        return int(value.strip())

    def worker(name, gpu, command, timeout=10800):
        with slots[gpu]:
            with starts[gpu]:
                wait_started = time.monotonic()
                while not stop.is_set():
                    if time.monotonic() - wait_started > 10800:
                        raise RuntimeError(f'{name}: GPU{gpu} has insufficient memory')
                    if time.monotonic() - last_start[gpu] >= 45 and free_memory(gpu) >= 9500:
                        break
                    stop.wait(3)
                if stop.is_set():
                    raise RuntimeError('matrix cancelled')
                if git('rev-parse', 'HEAD') != plan['source_commit'] or source_hashes() != plan['source_hashes']:
                    raise RuntimeError('execution source changed during the matrix')
                log_path = output / 'logs' / (name + '.log')
                log_path.parent.mkdir(exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                    PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                    PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128,garbage_collection_threshold:0.6')
                with guard:
                    if stop.is_set():
                        raise RuntimeError('matrix cancelled')
                    with log_path.open('x') as log:
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                    processes[name] = process
                    last_start[gpu] = time.monotonic()
                    state['jobs'][name] = dict(status='running', gpu=gpu, pid=process.pid,
                        command=command, log=str(log_path), seconds=0., peak_nvml_mib=0)
                    save_state()
                print(f'START {name} GPU{gpu} pid={process.pid}', flush=True)
            started = time.monotonic()
            while process.poll() is None:
                if stop.wait(5):
                    raise RuntimeError('matrix cancelled')
                elapsed = time.monotonic() - started
                if elapsed > timeout:
                    raise TimeoutError(f'{name}: stage timeout')
                memory = 0
                lines = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                    '--format=csv,noheader,nounits'], text=True).splitlines()
                for line in lines:
                    try:
                        pid, used = map(int, line.split(','))
                        if os.getpgid(pid) == process.pid:
                            memory += used
                    except (ValueError, ProcessLookupError):
                        pass
                with guard:
                    entry = state['jobs'][name]
                    entry.update(seconds=elapsed, peak_nvml_mib=max(entry['peak_nvml_mib'], memory))
                    save_state()
            result = process.wait()
            with guard:
                state['jobs'][name].update(status='complete' if result == 0 else 'failed',
                                           returncode=result, seconds=time.monotonic() - started)
                if result == 0:
                    # A successful run has joined its children. Keep a group
                    # with unexpected survivors registered for failure cleanup.
                    for _ in range(50):
                        try:
                            os.killpg(process.pid, 0)
                        except ProcessLookupError:
                            processes.pop(name)
                            break
                        time.sleep(.1)
                    if name in processes:
                        raise RuntimeError(f'{name}: child process group survived its leader')
                save_state()
            print(f'END {name} rc={result}', flush=True)
            if result:
                raise RuntimeError(f'{name} failed; inspect {log_path}')

    def run_command(config, target):
        return [sys.executable, '-B', 'run.py', '--config', CONFIG + config + '.yaml',
                '--seed', '43', '--output', str(target)]

    def batch(entries):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, *entry) for entry in entries]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                cleanup()
                raise

    def verify_smoke(name):
        run = output / 'smoke' / name / SCENE
        record = json.loads((run / 'flow4d/final_refine_manifest.json').read_text())
        if record['status'] != 'complete' or record['iterations'] != 20:
            raise RuntimeError('native smoke did not complete automatic refinement')
        import torch
        saved = torch.load(run / 'flow4d/flow4d_map.pt', map_location='cpu')
        if not saved['refinement_completed'] or saved['nframes'] != 160:
            raise RuntimeError('native smoke checkpoint stage/frame count mismatch')
        for tensor in [*saved['state'].values(), *saved['offsets'], *(saved.get('temporal_state') or {}).values()]:
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise RuntimeError('nonfinite native smoke parameter')
        if saved['source_commit'] != plan['source_commit'] or record['source_commit'] != plan['source_commit']:
            raise RuntimeError('native smoke source commit differs from the sealed runtime')
        events = [json.loads(line) for line in (run / 'flow4d/prebirth_pose.jsonl').read_text().splitlines()]
        if not events:
            raise RuntimeError('native smoke has no camera optimization journal')
        for event in events:
            if event['source_w2c_before'] != event['source_w2c_after']:
                raise RuntimeError('prebirth optimization modified a source camera')
        if name == 'smoke_fourier_pose':
            from src.flow_droid.mapping.checkpoint import _validate_fourier_checkpoint
            if saved['options']['temporal_model'] != 'fourier' or saved['options']['fourier_profile'] != 'faithful':
                raise RuntimeError('native smoke did not use faithful Fourier')
            _validate_fourier_checkpoint(saved, saved['options'])
            successful = [event for event in events if event['status'] == 'optimized'
                          and event['fallback'] is None and event['updates'] > 0
                          and event['support_pixels'] >= 256 and event['render_calls'] >= 3
                          and event['objective_best'] < event['objective_initial']
                          and event['max_translation_gradient'] > 0 and event['max_rotation_gradient'] > 0
                          and event['active_w2c_before'] != event['active_w2c_after']]
            if not successful:
                raise RuntimeError('native camera smoke had no supported, gradient-driven pose improvement')
        elif any(event['updates'] or event['status'] != 'disabled' for event in events):
            raise RuntimeError('disabled-pose control unexpectedly optimized cameras')
        (run / 'paired_evaluation.json').read_text()

    locks = []
    try:
        common = Path(git('rev-parse', '--git-common-dir')).resolve().parent
        for gpu in (2, 3):
            handle = (common / f'.sequence-resume-gpu{gpu}.lock').open('a')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(handle)
        batch([(name, gpu, run_command(name, output / 'smoke' / name)) for name, gpu in smoke])
        for name, _ in smoke:
            verify_smoke(name)
        smoke_run = output / 'smoke/smoke_fourier_pose' / SCENE
        batch([('smoke_fourier_native_gradient', 3,
                [sys.executable, '-B', 'scripts/check_fourier_native_gradients.py',
                 '--checkpoint', str(smoke_run / 'flow4d/flow4d_map.pt'),
                 '--output', str(smoke_run / 'native_gate')])])
        state['native_smoke_verified'] = True
        save_state()
        if not args.smoke_only:
            batch([(arm, GPUS[arm], run_command(arm, output / 'full' / arm)) for arm in ARMS])
            evaluations = []
            reference = output / 'full/gmm_pose0' / SCENE
            for arm in ARMS:
                run = output / 'full' / arm / SCENE
                for kind, source in [('own', run), *([] if arm == 'gmm_pose0' else [('common', reference)])]:
                    target = run / ('evaluation_' + kind)
                    command = [sys.executable, '-B', 'scripts/evaluate_full_sequence.py',
                        '--checkpoint', str(run / 'flow4d/flow4d_map.pt'), '--source-run', str(source),
                        '--output', str(target), '--device', 'cuda:0', '--pose-source', 'source']
                    evaluations.append((arm + '_eval_' + kind, GPUS[arm], command))
            batch(evaluations)
        state['status'] = 'complete'
        save_state()
    except BaseException as error:
        cleanup()
        state.update(status='failed', error=repr(error))
        save_state()
        raise
    finally:
        for handle in locks:
            handle.close()


if __name__ == '__main__':
    main()
