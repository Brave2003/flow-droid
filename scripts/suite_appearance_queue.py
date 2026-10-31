"""Resumable full-sequence queue. Run only after the legacy queue is stopped.

State and logs live under Outputs/suite_appearance_queue. No CUDA modules are
imported here; workers run in the flow-droid conda environment.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
# The main checkout shares Outputs with the archived execution checkout, but
# its generated suite configs are only present in that checkout.
if not (ROOT / 'configs/flow_droid/suite_full/resolved').is_dir():
    archive = ROOT / 'C:workspacefilestmpflow-droid-fused-reliability-20261029'
    if (archive / 'configs/flow_droid/suite_full/resolved').is_dir():
        ROOT = archive
MANIFEST = ROOT / 'Outputs/suite_full_queue_manifest.json'
QUEUE = ROOT / 'Outputs/suite_appearance_queue'
GAP = 60
MAX_RETRIES = 2
EXCLUSIVE = 'freiburg3_walking_rpy'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity(pid):
    """Return Linux start ticks and exact command; zombies are not alive."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        fields = stat[stat.rfind(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return {'pid': pid, 'start': int(fields[19]),
                'cmd': [x.decode() for x in cmd if x], 'pgid': int(fields[2])}
    except (OSError, ValueError, UnicodeError, IndexError):
        return None


def same_process(record):
    current = identity(record['pid'])
    return bool(current and all(current[k] == record[k] for k in ('start', 'cmd', 'pgid')))


def processes():
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            p = identity(int(path.name))
            if p:
                yield p


def option(cmd, name):
    try:
        return cmd[cmd.index(name) + 1]
    except (ValueError, IndexError):
        return None


def worker(p, items):
    """Recognize the actual Python worker, not its conda/shell wrappers."""
    cmd = p['cmd']
    if len(cmd) < 2 or not Path(cmd[0]).name.startswith('python'):
        return None
    script = Path(cmd[1]).name
    if script not in ('run.py', 'refine_flow4d.py', 'evaluate_full_sequence.py'):
        return None
    try:
        cwd = Path(os.readlink(f"/proc/{p['pid']}/cwd"))
        env = Path(f"/proc/{p['pid']}/environ").read_bytes().split(b'\0')
        gpu = next(x.decode().split('=', 1)[1] for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES='))
        def absolute(value):
            return (cwd / value).resolve() if value else None
        output = absolute(option(cmd, '--output'))
        for item in items:
            scene = item['scene']
            if gpu != item['gpu'][-1]:
                continue
            if script == 'run.py':
                match = absolute(option(cmd, '--config')) == (ROOT / item['config']).resolve()
                source = output / scene if output else None
                stage = 'run'
                match &= option(cmd, '--seed') == '43' and option(cmd, '--max-frames') == '-1'
            else:
                source = absolute(option(cmd, '--source-run'))
                match = bool(source and source.name == scene and output and source in output.parents)
                stage = 'refine' if script == 'refine_flow4d.py' else 'evaluate'
                if stage == 'refine':
                    match &= (option(cmd, '--iterations') == '4500' and
                              option(cmd, '--isotropic-weight') in ('0', '0.0') and
                              option(cmd, '--view-limit') == '0' and '--keyframes-only' not in cmd and
                              absolute(option(cmd, '--checkpoint')) == source / 'flow4d/before_refine.pt')
                else:
                    match &= (option(cmd, '--pose-source') == 'source' and
                              absolute(option(cmd, '--checkpoint')) == output.parent / 'flow4d/flow4d_map.pt' and
                              '--frame-ids' not in cmd)
            if match and source and output:
                return scene, stage, str(source), str(output)
    except (OSError, StopIteration, ValueError, TypeError):
        pass
    return None


def _config_value(value):
    if isinstance(value, dict):
        return value
    try:
        path = Path(value)
        return yaml.safe_load(path.read_text())
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return None


def online_complete(source, expected_config=None):
    try:
        if expected_config is not None:
            actual = _config_value(source / 'cfg.yaml')
            expected = _config_value(expected_config)
            if not isinstance(actual, dict) or not isinstance(expected, dict):
                return False
            # A retry uses a different output directory, but the experiment
            # configuration must otherwise match the resolved manifest config.
            actual['data'] = dict(actual['data'])
            expected['data'] = dict(expected['data'])
            actual['data'].pop('output', None)
            expected['data'].pop('output', None)
            if actual != expected:
                return False
        report = read_json(source / 'paired_evaluation.json')
        return bool(report and report['system'] == 'flow-droid' and
                    report['tracking']['sources']['offline_filled']['sha256'] ==
                    digest(source / 'traj/est_poses_full.txt') and
                    (source / 'flow4d/before_refine.pt').stat().st_size and
                    (source / 'cfg.yaml').stat().st_size)
    except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return False


def refine_complete(source, refine):
    try:
        m = read_json(refine / 'refine_manifest.json')
        opts = m['effective_options']
        return bool(m['additional_refinement_iterations'] == 4500 and not m['keyframes_only'] and
                    opts['isotropic_weight'] == 0 and opts['refine_view_limit'] == 0 and
                    m['checkpoint']['sha256'] == digest(source / 'flow4d/before_refine.pt') and
                    m['source_config']['sha256'] == digest(source / 'cfg.yaml') and
                    (refine / 'flow4d/flow4d_map.pt').stat().st_size)
    except (OSError, KeyError, TypeError):
        return False


def evaluation_complete(source, refine, evaluation):
    try:
        m = read_json(evaluation / 'metrics.json')
        n = m['frame_count']
        ids = m['evaluated_frame_ids']
        return bool(isinstance(n, int) and n > 0 and ids == list(range(n)) and
                    len(m['frames']) == n and [x['frame_id'] for x in m['frames']] == ids and
                    m['protocol'].startswith('all input frames') and m['pose_source'] == 'source' and
                    isinstance(m['mean_all'], dict) and
                    m['hashes']['checkpoint'] == digest(refine / 'flow4d/flow4d_map.pt') and
                    m['hashes']['effective_config'] == digest(source / 'cfg.yaml') and
                    m['hashes']['trajectory'] == digest(source / 'traj/est_poses_full.txt'))
    except (OSError, KeyError, TypeError):
        return False


def capacity(gpu, scene, active, last, now):
    jobs = [x for x in active if x['gpu'] == gpu]
    return (now - last.get(gpu, 0) >= GAP and len(jobs) < 2 and
            not (gpu == 'gpu3' and (scene == EXCLUSIVE and jobs or
                                     any(x['scene'] == EXCLUSIVE for x in jobs))))


def command(item, stage, source, target):
    prefix = ['conda', 'run', '--no-capture-output', '-n', 'flow-droid', 'python']
    if stage == 'run':
        return prefix + ['run.py', '--config', str(ROOT / item['config']), '--seed', '43',
                         '--max-frames', '-1', '--output', str(target)]
    if stage == 'refine':
        return prefix + ['scripts/refine_flow4d.py', '--checkpoint', str(source / 'flow4d/before_refine.pt'),
                         '--source-run', str(source), '--output', str(target), '--device', 'cuda:0',
                         '--iterations', '4500', '--isotropic-weight', '0', '--view-limit', '0']
    return prefix + ['scripts/evaluate_full_sequence.py', '--checkpoint', str(Path(item['refine']) / 'flow4d/flow4d_map.pt'),
                     '--source-run', str(source), '--output', str(target), '--device', 'cuda:0',
                     '--pose-source', 'source']


def main():
    manifest = json.loads(MANIFEST.read_text())
    items = manifest['sequences']
    if (len(items) != 14 or len({x['scene'] for x in items}) != 14 or
            any(x['gpu'] not in ('gpu1', 'gpu3') or x['seed'] != 43 or x['max_frames'] != -1 or
                x['fixed_refine_iterations'] != 4500 or x['fixed_refine_isotropic_weight'] != 0 for x in items)):
        raise RuntimeError('unexpected queue manifest')
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / 'lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = QUEUE / 'state.json'
        state = read_json(state_path) if state_path.exists() else None
        manifest_hash = digest(MANIFEST)
        if state_path.exists() and not state:
            raise RuntimeError('unreadable state')
        if state and state['manifest_hash'] != manifest_hash:
            raise RuntimeError('manifest changed since queue state was written')
        if not state:
            state = {'manifest_hash': manifest_hash, 'last_start': {}, 'jobs': {}}
        jobs = state['jobs']
        for x in items:
            source = (ROOT / x['output'] / x['scene']).resolve()
            jobs.setdefault(x['scene'], {'scene': x['scene'], 'gpu': x['gpu'], 'stage': 'run',
                                          'source': str(source), 'refine': str(source / 'refine_4500_iso0'),
                                          'evaluation': str(source / 'refine_4500_iso0/evaluation'),
                                          'retries': 0, 'history': []})
        children = {}
        while True:
            now = time.time()
            ps = list(processes())
            legacy = any(len(p['cmd']) > 1 and Path(p['cmd'][1]).name == 'run_suite_full_queue.py' for p in ps)
            watcher = any(len(p['cmd']) > 1 and Path(p['cmd'][1]).name == 'watch_refine_stages.py' for p in ps)
            found = {}
            unknown_gpus = set()
            for p in ps:
                w = worker(p, items)
                if w:
                    scene, stage, source, output = w
                    found.setdefault(scene, []).append((p, stage, source, output))
                elif (len(p['cmd']) > 1 and Path(p['cmd'][0]).name.startswith('python') and
                      Path(p['cmd'][1]).name in ('run.py', 'refine_flow4d.py', 'evaluate_full_sequence.py')):
                    try:
                        env = Path(f"/proc/{p['pid']}/environ").read_bytes().split(b'\0')
                        cuda = next(x.decode().split('=', 1)[1] for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES='))
                        unknown_gpus.update('gpu' + g for g in cuda.split(',') if g in ('1', '3'))
                    except (OSError, StopIteration, UnicodeError):
                        unknown_gpus.update(('gpu1', 'gpu3'))
            for item in items:
                j = jobs[item['scene']]
                matches = found.get(j['scene'], [])
                if len(matches) > 1:
                    j['blocked'] = 'multiple matching workers'
                    unknown_gpus.add(j['gpu'])
                    continue
                proc = j.get('process')
                if proc and proc.get('owned') and proc['pid'] in children:
                    child = children[proc['pid']]
                    rc = child.poll()
                    if rc is None and not proc.get('oom_signalled') and same_process(proc):
                        log = Path(proc['log'])
                        if log.exists() and 'out of memory' in log.read_text(errors='replace').lower():
                            # Only a group created by this scheduler and still
                            # anchored by the exact recorded process is eligible.
                            if proc['pgid'] == proc['pid']:
                                try:
                                    os.killpg(proc['pgid'], signal.SIGTERM)
                                    proc['oom_signalled'] = True
                                except ProcessLookupError:
                                    pass
                    if rc is not None:
                        child.wait()
                        del children[proc['pid']]
                        proc['returncode'] = rc
                if matches and not proc:
                    p, stage, source, output = matches[0]
                    j.update(stage=stage, source=source, process={**p, 'owned': False})
                    if stage == 'refine':
                        j['refine'] = output
                        j['evaluation'] = str(Path(output) / 'evaluation')
                    if stage == 'evaluate':
                        j['evaluation'] = output
                        j['refine'] = str(Path(output).parent)
                    state['last_start'][j['gpu']] = now
                    proc = j['process']
                if proc and same_process(proc):
                    continue
                if proc and matches:
                    # A wrapper can exit before its child: keep the GPU reserved.
                    p, stage, source, output = matches[0]
                    if stage != j['stage'] or source != j['source']:
                        j['blocked'] = 'worker conflicts with recorded process'
                    else:
                        j['process'] = {**p, 'owned': False}
                    continue
                if proc:
                    j.pop('process')
                    rc = proc.get('returncode')
                    j['history'].append({'stage': j['stage'], 'returncode': rc, 'pid': proc['pid']})
                    if rc not in (0, None):
                        log = Path(proc['log']) if proc.get('log') else None
                        text = log.read_text(errors='replace').lower() if log and log.exists() else ''
                        # Do not touch adopted process groups. Refuse a retry while
                        # any member of an owned group still exists.
                        group_live = any(p['pgid'] == proc['pgid'] for p in ps)
                        if 'out of memory' in text and j['retries'] < MAX_RETRIES and not group_live:
                            j['retries'] += 1
                            j['history'][-1]['reason'] = 'out of memory'
                            j['fresh'] = True
                        else:
                            j['blocked'] = 'worker failed or retry limit reached'
                            continue
                    elif not ((j['stage'] == 'run' and online_complete(Path(j['source']), ROOT / item['config'])) or
                              (j['stage'] == 'refine' and refine_complete(Path(j['source']), Path(j['refine']))) or
                              (j['stage'] == 'evaluate' and evaluation_complete(Path(j['source']), Path(j['refine']), Path(j['evaluation'])))):
                        j['blocked'] = 'worker exited without verified completion'
                        continue
                if j.get('launching'):
                    j['blocked'] = 'launch interrupted before process identity was recorded'
                    continue
                if j.get('blocked'):
                    continue
                source, refine, evaluation = map(Path, (j['source'], j['refine'], j['evaluation']))
                if online_complete(source, ROOT / item['config']):
                    if refine_complete(source, refine):
                        j['stage'] = 'done' if evaluation_complete(source, refine, evaluation) else 'evaluate'
                    else:
                        j['stage'] = 'refine'
                elif source.exists() and not j.get('fresh'):
                    j['blocked'] = 'online completion cannot be verified'
            active = [j for j in jobs.values() if j.get('process')]
            for item in items:
                j = jobs[item['scene']]
                stage = j['stage']
                if (legacy or j['gpu'] in unknown_gpus or j.get('blocked') or j.get('process') or stage == 'done' or
                    watcher and j['gpu'] == 'gpu1' or
                    not capacity(j['gpu'], j['scene'], active, state['last_start'], now)):
                    continue
                source = Path(j['source'])
                if stage == 'run':
                    target = source.parent
                    if j.pop('fresh', False):
                        target = QUEUE / 'attempts' / j['scene'] / f"run_{j['retries']}"
                        source = target / j['scene']
                        j.update(source=str(source), refine=str(source / 'refine_4500_iso0'),
                                 evaluation=str(source / 'refine_4500_iso0/evaluation'))
                    if source.exists():
                        j['blocked'] = 'run output already exists'
                        continue
                elif stage == 'refine':
                    target = Path(j['refine'])
                    if j.pop('fresh', False):
                        target = source / f"refine_4500_iso0_retry{j['retries']}"
                        j.update(refine=str(target), evaluation=str(target / 'evaluation'))
                else:
                    target = Path(j['evaluation'])
                    if j.pop('fresh', False):
                        target = Path(j['refine']) / f"evaluation_retry{j['retries']}"
                        j['evaluation'] = str(target)
                if stage != 'run' and target.exists() and any(target.iterdir()):
                    j['blocked'] = 'stage output exists but is not verified complete'
                    continue
                cmd = command({**item, 'refine': j['refine']}, stage, source, target)
                log = QUEUE / 'logs' / f"{j['scene']}_{stage}_{len(j['history'])}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                j['launching'] = {'command': cmd, 'time': now}
                atomic_json(state_path, state)
                with log.open('x') as f:
                    child = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': j['gpu'][-1],
                                             'PYTHONUNBUFFERED': '1'}, stdout=f, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                p = identity(child.pid)
                if not p:
                    child.wait()
                    raise RuntimeError('could not establish launched process identity')
                children[child.pid] = child
                j['process'] = {**p, 'owned': True, 'log': str(log)}
                j.pop('launching')
                state['last_start'][j['gpu']] = now
                active.append(j)
                atomic_json(state_path, state)
            atomic_json(state_path, state)
            atomic_json(QUEUE / 'heartbeat.json', {'time': now, 'legacy_runner_active': legacy,
                                                   'watcher_active': watcher})
            if (all(j['stage'] == 'done' or j.get('blocked') for j in jobs.values()) and
                    not any(j.get('process') for j in jobs.values())):
                return
            time.sleep(10)


if __name__ == '__main__':
    main()
