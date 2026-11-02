#!/usr/bin/env python3
"""Accepted bootstrap+BA on all local BONN/TUM inputs; read-only dry-run by default."""
import argparse
from collections import Counter
import copy
import csv
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_localization_four_matrix as worker_tools
from scripts import run_flow4d_hybrid_matrix as hybrid
from scripts import evaluate_flow4d_hybrid_matrix as evaluation

BASE = 'c207fc056217076ca7fd636711b97c7cfca8c71e'
CONFIGS = ROOT/'configs/flow_droid/accepted_bonn_tum_20261102'
DEFAULT_ROOT = Path('/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/accepted_bonn_tum_all_20261102')
NATIVE_GATES = DEFAULT_ROOT.parent/'localization_hybrid_tracking_20261102/preflight/native_gates_receipt.json'
LEARNED_PRIORS = DEFAULT_ROOT/'preparation/learned_prior_dependencies_initial.json'
GPUS = (1, 2, 3)
PYTHON = worker_tools.PYTHON
COMPARATORS = ('bonn_synchronous', 'bonn_synchronous2', 'bonn_placing_nonobstructing_box2')
read_json, write_json, digest = hybrid.read_json, worker_tools.write_json, worker_tools.digest
SCENES = read_json(CONFIGS/'manifest.json')
SCENES = {s:SCENES[s] for s in (*COMPARATORS,*(s for s in SCENES if s not in COMPARATORS))}
ALLOWED_ADDITIONS = {'scripts/run_accepted_bonn_tum.py', 'configs/flow_droid/accepted_bonn_tum_20261102/manifest.json'} | {
    f'configs/flow_droid/accepted_bonn_tum_20261102/{scene}.yaml' for scene in SCENES}
POLICY = dict(gpus=list(GPUS), short_max_inputs=400, max_short_tasks=2,
              base_train_mib=18000, base_eval_mib=6000, concurrent_graph_damping_arrays=2,
              long_exclusive=True, pairing='one short train plus one short eval with resident future-growth reserve')
OVERLAY = {'tracking': {'causal_tracking': True, 'localization_experiments': {
    'bootstrap': True, 'ba_weights': True, 'information_keyframes': False, 'flow_init': False}},
    'mapping': {'flow4d': {'geometric_pose_window': 0, 'pose_window': 0,
                         'refine_opacity_only': False, 'causal_pose_iterations': 0}}}
VALIDATED = {}


def task_class(count):
    if type(count) is not int or count <= 0:
        raise ValueError('positive actual native reader count required')
    return 'short' if count <= 400 else 'long'


def capacity(scene, count):
    task_class(count)
    return 350 if scene in COMPARATORS else min(1024, max(350, count+16))


def expected_config(scene):
    from src.config import load_config, update_recursive
    info = SCENES[scene]
    cfg = copy.deepcopy(load_config(str(ROOT/info['baseline'])))
    update_recursive(cfg, copy.deepcopy(OVERLAY))
    cfg['scene'] = scene
    cfg['cam'].update(info['camera_override'])
    cfg['data']['input_folder'] = info['input_path']
    cfg['tracking']['buffer'] = capacity(scene, info['count'])
    return cfg


def validate_config(cfg, scene):
    if scene not in SCENES:
        raise ValueError('unknown scene')
    actual, expected = copy.deepcopy(cfg), expected_config(scene)
    for value in (actual, expected):
        value.pop('inherit_from', None)
        value['data'].pop('output', None)
    if actual != expected:
        raise ValueError(f'{scene}: effective accepted policy/calibration/capacity changed')
    if (cfg['max_frames'], cfg['stride'], cfg['setup_seed']) != (-1, 1, 43):
        raise ValueError('full stride1 seed43 required')


def config_validation(scene):
    from src.config import load_config
    cfg = load_config(str(CONFIGS/f'{scene}.yaml'))
    validate_config(cfg, scene)
    return cfg


def resource_record(scene, cfg):
    """Byte arithmetic from unchanged DepthVideo.__init__; no CUDA allocation."""
    h, w = cfg['cam']['H_out'], cfg['cam']['W_out']
    small, full = (h//8)*(w//8), h*w
    # timestamp, dirty/npc, pose7, three lowres float maps, two full float maps,
    # intrinsics4, scale/shift, full+small bool masks, three half128 feature maps.
    gpu = 4+2+7*4+3*small*4+2*full*4+4*4+2*4+full+small+3*128*small*2
    cpu = 3*full*4
    if cfg['tracking']['uncertainty_params']['activate']:
        features = cfg['tracking']['uncertainty_params']['feature_dim']
        gpu += features*small*4+2*small*4
        cpu += (h//14)*(w//14)*features*4
    slots = cfg['tracking']['buffer']
    # Main graph and causal/filler graph damping may coexist, float32 lowres each.
    admission_slot = gpu+2*small*4
    train = 18000+math.ceil((slots-350)*admission_slot/(1024**2))
    return dict(buffer=slots, original_buffer=350, allocation_delta=slots-350,
                offline_scratch_slots=16, slot_gpu_bytes=gpu, slot_cpu_bytes=cpu,
                slot_gpu_mib=gpu/(1024**2), admission_slot_gpu_bytes=admission_slot,train_budget_mib=train,
                note='Allocation only; fixed native storage. The 1024 cap is not a keyframe-count guarantee.')


def admission(gpu, count, kind, owned, free_mib, gpu_uuid, candidate_budget=None):
    result = dict(allowed=False, frame_count=count, task_class=task_class(count), kind=kind,
                  gpu=gpu, gpu_uuid=gpu_uuid, measured_free_mib=free_mib, owned_before=owned)
    def reject(reason):
        return dict(result, reason=reason)
    if gpu not in GPUS or kind not in ('train', 'eval') or not gpu_uuid:
        return reject('unauthorized or unknown GPU/kind/UUID')
    if not isinstance(free_mib, (int,float)) or not math.isfinite(free_mib) or free_mib < 0:
        return reject('free-memory sample unavailable')
    if len(owned) >= 2 or (count > 400 and owned):
        return reject('long exclusivity or short task ceiling')
    reserve = 0
    for row in owned:
        try:
            if (task_class(row.get('frame_count')) != 'short' or row.get('task_class') != 'short'
                    or row.get('gpu_uuid') != gpu_uuid or row.get('kind') not in ('train','eval')):
                return reject('long or unknown resident identity/class')
        except ValueError:
            return reject('unknown resident count')
        if row['kind'] == kind:
            return reject('same-kind pairing prohibited')
        for key in ('current_owned_mib','budget_mib'):
            value = row.get(key)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
                return reject('unknown resident memory/budget')
        if row['budget_mib'] <= 0:
            return reject('unknown resident budget')
        reserve += max(0, row['budget_mib']-row['current_owned_mib'])
    budget = candidate_budget if candidate_budget is not None else (18000 if kind=='train' else 6000)
    if not isinstance(budget,(int,float)) or not math.isfinite(budget) or budget < (18000 if kind=='train' else 6000):
        return reject('invalid candidate budget')
    required = budget+reserve
    return dict(result, allowed=free_mib>=required, budget_mib=budget,
                resident_future_growth_mib=reserve, required_free_mib=required,
                reason='admitted' if free_mib>=required else 'insufficient free memory including resident future growth')


def compare_gated_source(current, gated):
    for name, value in gated['files'].items():
        if current['files'].get(name) != value:
            raise RuntimeError(f'gated native runtime changed: {name}')
    extra = set(current['files'])-set(gated['files'])
    allowed = ALLOWED_ADDITIONS | hybrid.ALLOWED_ADDITIONS
    if not extra <= allowed:
        raise RuntimeError(f'ungated additions: {sorted(extra-allowed)}')
    for key in ('native','weights','python'):
        if current[key] != gated[key]:
            raise RuntimeError(f'gated {key} changed')


def verify_base_source():
    changed = subprocess.check_output(['git','diff','--name-status',BASE,'HEAD','--','src','scripts','configs','run.py'],cwd=ROOT,text=True)
    for row in changed.splitlines():
        status, name = row.split('\t',1)
        if status != 'A' or name not in ALLOWED_ADDITIONS:
            raise RuntimeError(f'accepted source differs from {BASE}: {row}')


def native_gates(path, runtime):
    receipt = read_json(path)
    gated = read_json(receipt['gated_source_seal']['path'])
    compare_gated_source(runtime, gated)
    # The old independent gate validator accepts its original two harness additions.
    # Supply those exact original files; verify every new reviewed path above separately.
    original = dict(runtime, files={k:v for k,v in runtime['files'].items() if k not in ALLOWED_ADDITIONS})
    hybrid.validate_native_gates(path, original)
    return receipt


def associations(reader, folder):
    """Record exact native associations, including GT indices/timestamps and FPS filter."""
    import numpy as np
    folder = Path(folder)
    pose = folder/('groundtruth.txt' if (folder/'groundtruth.txt').is_file() else 'pose.txt')
    rgb, depth, gt = [reader.parse_list(str(p)) for p in (folder/'rgb.txt',folder/'depth.txt',pose)]
    times = [x[:,0].astype(np.float64) for x in (rgb,depth,gt)]
    pairs = reader.associate_frames(*times)
    selected = []
    for i,j,k in pairs:
        if selected and times[0][i]-selected[-1]['rgb_timestamp'] <= 1/60:
            continue
        selected.append(dict(frame_id=len(selected),rgb_index=int(i),depth_index=int(j),gt_index=int(k),
            rgb_timestamp=float(times[0][i]),depth_timestamp=float(times[1][j]),gt_timestamp=float(times[2][k]),
            rgb_path=str((folder/rgb[i,1]).resolve()),depth_path=str((folder/depth[j,1]).resolve())))
    if ([r['rgb_path'] for r in selected] != [str(Path(p).resolve()) for p in reader.color_paths]
            or [r['depth_path'] for r in selected] != [str(Path(p).resolve()) for p in reader.depth_paths]):
        raise ValueError('association reconstruction differs from native reader')
    return selected, pose


def input_seal():
    from src.utils.datasets import get_dataset
    import torch
    import cv2
    scenes = {}
    for scene, info in SCENES.items():
        cfg = config_validation(scene)
        cfg['save_gt_poses'] = False
        reader = get_dataset(cfg, device='cpu', rectify_depth=True)
        if len(reader) != info['count']:
            raise ValueError(f'{scene}: native reader count changed')
        rows, pose = associations(reader, cfg['data']['input_folder'])
        samples = []
        for i in sorted({0,len(reader)//2,len(reader)-1}):
            raw_rgb = cv2.imread(reader.color_paths[i],cv2.IMREAD_UNCHANGED)
            raw_depth = cv2.imread(reader.depth_paths[i],cv2.IMREAD_UNCHANGED)
            if (raw_rgb is None or raw_depth is None
                    or list(raw_rgb.shape) != [cfg['cam']['H'],cfg['cam']['W'],3]
                    or list(raw_depth.shape) != [cfg['cam']['H'],cfg['cam']['W']]):
                raise ValueError(f'{scene}: original RGB/depth dimensions differ from full camera record')
            _, rgb, depth, _ = reader[i]
            if (list(rgb.shape) != [1,3,cfg['cam']['H_out'],cfg['cam']['W_out']]
                    or list(depth.shape) != [cfg['cam']['H_out'],cfg['cam']['W_out']]
                    or not torch.isfinite(rgb).all() or not torch.isfinite(depth).all()
                    or not (depth>0).any()):
                raise ValueError(f'{scene}: invalid rectified RGB/measured depth sample {i}')
            samples.append(dict(frame_id=i,rgb_shape=list(rgb.shape),depth_shape=list(depth.shape),
                finite=True,positive_depth_pixels=int((depth>0).sum()),
                depth_min_positive_m=float(depth[depth>0].min()),depth_max_m=float(depth.max())))
        folder = Path(cfg['data']['input_folder'])
        paths = {Path(p).resolve() for p in [folder/'rgb.txt',folder/'depth.txt',pose,*reader.color_paths,*reader.depth_paths]}
        files = {}
        for path in sorted(paths):
            before = path.stat()
            sha = digest(path)
            after = path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise RuntimeError(f'input changed while sealing: {path}')
            files[str(path)] = dict(size=after.st_size,mtime_ns=after.st_mtime_ns,sha256=sha)
        scenes[scene] = dict(frame_count=len(reader),task_class=task_class(len(reader)),files=files,
            associations=rows,camera=cfg['cam'],reader_intrinsics=reader.get_intrinsic().tolist(),
            rectify_depth=True,samples=samples,resource=resource_record(scene,cfg))
    return scenes


verify_inputs = hybrid.verify_inputs


def verify_formal_seal(seal):
    worker_tools.verify_seal(seal['runtime'])
    verify_base_source()
    hybrid.verify_evaluation_dependencies(seal)
    if seal['protocol'] != POLICY or seal['manifest_sha256'] != digest(CONFIGS/'manifest.json'):
        raise RuntimeError('batch protocol/inventory changed')
    if digest(seal['input_seal']['path']) != seal['input_seal']['sha256']:
        raise RuntimeError('immutable input association/hash seal changed')
    pin = seal['learned_priors']
    if digest(pin['path']) != pin['sha256']:
        raise RuntimeError('learned-prior dependency receipt changed')
    worker_tools.verify_input_stats({'learned_priors':read_json(pin['path'])})


def live_owned(root):
    """Account for every historical owned group, including preflight and old attempts."""
    owned, seen = {g:[] for g in GPUS}, set()
    attempts = {p.parent for name in ('worker_state.json','launch.json') for p in Path(root).rglob(name)}
    for attempt in sorted(attempts):
        if worker_tools.attempt_status(attempt) not in ('running','orphaned'):
            continue
        job = read_json(attempt/'job.json') if (attempt/'job.json').exists() else {}
        state = read_json(attempt/'worker_state.json') if (attempt/'worker_state.json').exists() else read_json(attempt/'launch.json')
        pgid = state.get('pgid')
        # An unknown live identity is still charged, never deduplicated with another unknown.
        identity = pgid if pgid is not None else str(attempt)
        if identity in seen:
            continue
        seen.add(identity)
        gpu = state.get('gpu',job.get('gpu'))
        if gpu not in GPUS:
            raise RuntimeError('owned live task has unauthorized/unknown GPU')
        count = job.get('frame_count')
        row = dict(attempt=str(attempt),scene=job.get('scene'),frame_count=count,
            task_class=job.get('task_class'),kind=state.get('kind',job.get('kind')),
            gpu=gpu,gpu_uuid=state.get('gpu_uuid',job.get('gpu_uuid')),pgid=pgid,
            supervisor_pid=state.get('supervisor_pid'),supervisor_start=state.get('supervisor_start'),
            worker_pid=state.get('worker_pid'),worker_start=state.get('worker_start'),
            budget_mib=job.get('budget_mib'),current_owned_mib=worker_tools.gpu_memory_used(gpu,pgid) if pgid else None)
        owned[gpu].append(row)
    return owned


def launchable(status, retry_failed):
    return status=='pending' or (retry_failed and status in ('failed','invalid','interrupted'))


def stage_command(attempt, scene, stage, train):
    attempt = Path(attempt)
    if stage == 'train':
        return [PYTHON,'run.py','--config',str(CONFIGS/f'{scene}.yaml'),'--seed','43','--output',str(attempt/'run')]
    if stage != 'own_source' or train is None:
        raise ValueError('only own-source render after own training is supported')
    run = Path(train)/'run'/scene
    return [PYTHON,'scripts/evaluate_full_sequence.py','--checkpoint',str(run/'flow4d/flow4d_map.pt'),
            '--source-run',str(run),'--output',str(attempt/'output'),'--device','cuda:0']


def status_for(root, scene, stage):
    base = Path(root)/'jobs'/scene/stage
    # A historical live attempt may never be hidden by a newer failed/dead directory.
    for attempt in sorted(base.glob('attempt-*')):
        status = worker_tools.attempt_status(attempt)
        if status in ('running','orphaned'):
            return attempt,status
    attempt = worker_tools.latest(base)
    status = 'pending' if attempt is None else worker_tools.attempt_status(
        attempt, lambda:stage_valid(attempt,scene,stage))
    return attempt,status


def require_own_run(root, scene, run):
    train, status = status_for(root,scene,'train')
    if status != 'complete' or Path(run).resolve() != (train/'run'/scene).resolve():
        raise ValueError('render must use own latest complete training run')
    return train


def localization_evidence(rows):
    boot = [r for r in rows if r.get('method')=='bootstrap_summary']
    pairs = [r for r in rows if r.get('method')=='bootstrap']
    ba = [r for r in rows if r.get('method')=='ba_weights']
    helpers = {}
    for row in ba:
        if row.get('conflict_cells',0)<0:
            raise ValueError('negative BA conflicts')
        key = str(row.get('cache_helper'))
        helper = helpers.setdefault(key,{})
        for name in ('cache_hits','cache_misses','raft_forward_count'):
            helper[name] = max(helper.get(name,0),row.get(name,0))
    return dict(bootstrap=dict(enabled=True,summaries=boot,pairs=pairs,
                pair_statuses=dict(Counter(r.get('status','unknown') for r in pairs)),executed=bool(boot),
                effective=any(r.get('updated',0)>0 for r in boot),
                unavailable_reason=None if boot else 'initialization event absent; input may not reach warmup'),
        ba_weights=dict(enabled=True,event_count=len(ba),executed=bool(ba),
            effective=any(r.get('conflict_cells',0)>0 for r in ba),
            conflict_positive_events=sum(r.get('conflict_cells',0)>0 for r in ba),
            conflict_cells=sum(r.get('conflict_cells',0) for r in ba),
            unique_pairs=len({(r.get('source_timestamp'),r.get('target_timestamp')) for r in ba}),
            statuses=dict(Counter(r.get('status','unknown') for r in ba)),cache_helpers=helpers),
        limit='Journal execution/effect evidence; no independent before/after tensor trace.')


def validate_causal_metadata(metadata, source, count):
    if (metadata.get('status') != 'complete' or len(source) != count
            or metadata.get('counts') != dict(Counter(r['status'] for r in source))):
        raise ValueError('causal metadata counts/horizon incomplete')


def validate_final_manifest(manifest, nodes):
    if (manifest.get('status') != 'complete' or manifest.get('iterations') != 4500
            or manifest.get('mode') != 'automatic final_refine, same online backend'
            or manifest.get('seed') != 43
            or manifest.get('effective_options',{}).get('isotropic_weight') != 0
            or sorted(manifest.get('training_frame_ids',[])) != sorted(nodes)):
        raise ValueError('automatic final4500 seed/isotropy/nodes mismatch')


def validate_checkpoint_payload(checkpoint, manifest, cfg, runtime):
    if (checkpoint.get('source_commit') != runtime['head']
            or not isinstance(checkpoint.get('source_hashes'),dict)
            or not isinstance(checkpoint.get('options'),dict)):
        raise ValueError('checkpoint source commit/hashes/effective options missing or foreign')
    hybrid.validate_provenance(checkpoint,runtime)
    if checkpoint['source_hashes'] != manifest.get('source_hashes'):
        raise ValueError('checkpoint source hashes differ from native final manifest')
    online = cfg['mapping']['flow4d']
    final = copy.deepcopy(online)
    final.update(refine_iterations=4500,refine_seed=43,
                 isotropic_weight=float(online['refine_isotropic_weight']))
    if (manifest.get('online_options') != online or manifest.get('effective_options') != final
            or checkpoint['options'] != final):
        raise ValueError('checkpoint/manifest options differ from accepted automatic final options')


def pruning_evidence(mapping):
    events = [e for r in mapping for e in r.get('pruning_events',[])]
    def total(event, name):
        values = event.get(name)
        if (not isinstance(values,dict) or set(values) != {'static','dynamic'}
                or any(type(v) is not int or v<0 for v in values.values())):
            raise ValueError('invalid static/dynamic pruning counter')
        return sum(values.values())
    if any(e.get('screen_radius_pruning') is not False or total(e,'screen_only_removed') != 0 for e in events):
        raise ValueError('screen-radius retention policy violated')
    return dict(event_count=len(events),events=events,
        screen_only_removed=sum(total(e,'screen_only_removed') for e in events),
        union_removed=sum(total(e,'union_removed') for e in events),
        note='Screen retention does not suppress opacity/world-scale or clone/split pruning.')


def record_training_evidence(attempt, scene, runtime):
    attempt = Path(attempt)
    run, count = attempt/'run'/scene, SCENES[scene]['count']
    from src.config import load_config
    if not worker_tools.verify_run(run,count,4500):
        raise ValueError('native full training/fill/final4500 incomplete')
    cfg = load_config(str(run/'cfg.yaml'))
    validate_config(cfg,scene)
    if Path(cfg['data']['output']).resolve() != (attempt/'run').resolve():
        raise ValueError('saved training config belongs to another attempt')
    hybrid.validate_refinement_records(run,4500,count)
    source, selected = evaluation.journals(run,count,'accepted')
    hybrid.check_activation(source,selected,'accepted')
    for name in ('causal_metadata.json','flow4d/final_refine_manifest.json'):
        hybrid.validate_provenance(read_json(run/name),runtime)
    metadata = read_json(run/'causal_metadata.json')
    validate_causal_metadata(metadata,source,count)
    checkpoint = evaluation.load_checkpoint(run/'flow4d/flow4d_map.pt')
    nodes = [int(i) for i in checkpoint['kf_list']]
    if (int(checkpoint['nframes']) != count or not checkpoint.get('refinement_completed') or not nodes
            or len(set(nodes)) != len(nodes) or any(i<0 or i>=count for i in nodes)):
        raise ValueError('checkpoint full horizon/nodes/refinement mismatch')
    manifest = read_json(run/'flow4d/final_refine_manifest.json')
    validate_final_manifest(manifest,nodes)
    validate_checkpoint_payload(checkpoint,manifest,cfg,runtime)
    mapping = evaluation.read_rows(run/'flow4d/mapping.jsonl')
    pruning = pruning_evidence(mapping)
    names = ['cfg.yaml','gt_poses.txt','traj/est_poses_full.txt','causal_trajectory.jsonl','causal_metadata.json',
             'localization_events.jsonl','flow4d/flow4d_map.pt','flow4d/final_refine_manifest.json',
             'flow4d/refinement.jsonl','flow4d/mapping.jsonl','flow4d/refinement_work.json']
    pins = {n:dict(path=str((run/n).resolve()),sha256=digest(run/n)) for n in names}
    evidence_path = attempt/'training_evidence.json'
    if evidence_path.exists():
        previous = read_json(evidence_path)
        if previous['pins'] != pins:
            raise ValueError('immutable training evidence changed')
        return previous
    dynamic = checkpoint['state']['dygs'].bool()
    evidence = dict(run=str(run.resolve()),scene=scene,frame_count=count,task_class=task_class(count),
        training_frame_ids=nodes,pins=pins,global_iteration=int(checkpoint['global_iteration']),
        gaussians=dict(total=int(dynamic.numel()),dynamic=int(dynamic.sum()),static=int(dynamic.numel()-dynamic.sum())),
        localization=localization_evidence(evaluation.read_rows(run/'localization_events.jsonl')),
        activation=evaluation.activation(source,None),online_mapping=hybrid.summarize_mapping(mapping),
        pruning=pruning,
        final_refine_manifest=manifest,work={p.name:read_json(p) for p in (run/'flow4d').glob('*work*.json')},
        resource=resource_record(scene,load_config(str(run/'cfg.yaml'))),worker_state=read_json(attempt/'worker_state.json'))
    write_json(evidence_path,evidence)
    return evidence


def validate_launch_identity(launch, state):
    for key in ('supervisor_pid','supervisor_start','pgid','gpu'):
        if launch.get(key) is None or launch[key] != state.get(key):
            raise ValueError(f'closed worker differs from original launch identity: {key}')


def validate_stage(attempt, scene, stage):
    attempt = Path(attempt)
    root = attempt.parents[3]
    seal_path = root/'source_seal.json'
    seal, job = read_json(seal_path), read_json(attempt/'job.json')
    if worker_tools.failure_evidence(attempt):
        raise ValueError('worker/child failure evidence retained')
    if (attempt/'worker.rc').read_text().strip() != '0':
        raise ValueError('actual worker returncode not zero')
    if worker_tools.attempt_status(attempt) != 'complete':
        raise ValueError('worker not successfully closed, or descendants live')
    state = read_json(attempt/'worker_state.json')
    hybrid.validate_worker_receipt(state,job)
    validate_launch_identity(read_json(attempt/'launch.json'),state)
    count = SCENES[scene]['count']
    if (job.get('scene'),job.get('stage'),job.get('frame_count'),job.get('task_class')) != (scene,stage,count,task_class(count)):
        raise ValueError('job scene/stage/full-count/class differs')
    if job.get('source_seal_sha256') != digest(seal_path):
        raise ValueError('job source seal differs')
    if stage == 'train':
        if job.get('command') != stage_command(attempt,scene,stage,None):
            raise ValueError('training command differs')
        record_training_evidence(attempt,scene,seal['runtime'])
        return
    run = Path(job['source_run'])
    train = require_own_run(root,scene,run)
    if job.get('command') != stage_command(attempt,scene,stage,train):
        raise ValueError('render command differs from full own-source command')
    evidence = record_training_evidence(train,scene,seal['runtime'])
    pins = dict(checkpoint=digest(run/'flow4d/flow4d_map.pt'),effective_config=digest(run/'cfg.yaml'),
                trajectory=digest(run/'traj/est_poses_full.txt'),evaluator=digest(ROOT/'scripts/evaluate_full_sequence.py'))
    validate_render_payload(read_json(attempt/'output/metrics.json'),count,evidence['training_frame_ids'],pins)


def validate_render_payload(payload, count, nodes, pins):
    if [r.get('frame_id') for r in payload.get('frames',[])] != list(range(count)):
        raise ValueError('render frame rows must cover native inputs exactly once in order')
    hybrid.validate_render_payload(payload,count,nodes,pins)


def stage_valid(attempt, scene, stage):
    try:
        # Polling-only cache: closed attempts are revalidated on any file-stat change.
        # Collection clears this cache and performs fresh artifact hashes/validation.
        attempt = Path(attempt)
        stats = [(str(p.relative_to(attempt)),p.stat().st_size,p.stat().st_mtime_ns)
                 for p in sorted(attempt.rglob('*')) if p.is_file()]
        key = (str(attempt.resolve()),scene,stage)
        if VALIDATED.get(key) == stats:
            return True
        validate_stage(attempt,scene,stage)
        VALIDATED[key] = [(str(p.relative_to(attempt)),p.stat().st_size,p.stat().st_mtime_ns)
                          for p in sorted(attempt.rglob('*')) if p.is_file()]
        return True
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return False


def metric_scope(records, ids):
    if not ids:
        return dict(status='unavailable',reason='empty declared support',frame_ids=[])
    try:
        return dict(status='available',frame_ids=ids,metrics=evaluation.aggregate(records,ids))
    except ValueError as exc:
        return dict(status='unavailable',reason=str(exc),frame_ids=ids)


def write_csv(path, rows, fields):
    with Path(path).open('w',newline='') as handle:
        out = csv.DictWriter(handle,fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def collect(root, require_complete=True):
    """CPU-only strict verification; failed scenes remain explicit in partial reports."""
    root = Path(root)
    VALIDATED.clear()
    seal, inputs = read_json(root/'source_seal.json'),read_json(root/'input_seal.json')
    admission_path = root/'admission_status.json'
    admissions = read_json(admission_path) if admission_path.is_file() else {}
    if admissions and admissions.get('source_seal_sha256') != digest(root/'source_seal.json'):
        raise RuntimeError('admission diagnostics belong to a different source seal')
    verify_formal_seal(seal)
    verify_inputs(inputs,full=True)
    if any(live_owned(root).values()):
        raise RuntimeError('owned workers/descendants remain live at collection')
    report, metrics, poses, resources, work = {},[],[],[],[]
    complete = 0
    for scene, info in SCENES.items():
        states = {s:status_for(root,scene,s) for s in ('train','own_source')}
        result = dict(frame_count=info['count'],task_class=task_class(info['count']),
            stages={s:dict(status=status,attempt=str(a) if a else None) for s,(a,status) in states.items()})
        for stage,(attempt,status) in states.items():
            decision = admissions.get('stages',{}).get(f'{scene}/{stage}',{})
            if status=='pending' and decision.get('status')=='unreachable':
                result['stages'][stage].update(reason=decision['reason'],resource_admission=decision)
            if attempt:
                state = read_json(attempt/'worker_state.json') if (attempt/'worker_state.json').exists() else {}
                resources.append(dict(scene=scene,stage=stage,status=status,frame_count=info['count'],task_class=task_class(info['count']),
                    returncode=state.get('returncode'),seconds=state.get('seconds'),peak_nvml_mib=state.get('peak_nvml_mib'),attempt=str(attempt)))
                if status=='invalid':
                    try: validate_stage(attempt,scene,stage)
                    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                        result['stages'][stage]['reason'] = str(exc)
                if state.get('failure_evidence'):
                    result['stages'][stage]['reason'] = state['failure_evidence']
        if states['train'][1] != 'complete':
            result.update(status='unavailable',reason='native train/render incomplete or invalid')
            for support in ('all','own_nontraining','online_nontraining'):
                for metric in evaluation.METRICS:
                    metrics.append(dict(scene=scene,support=support,metric=metric,mean=None,coverage=0,
                        status='unavailable',reason=result['reason']))
            for scope in ('causal_online','causal_online_nontraining','filled_offline'):
                poses.append(dict(scene=scene,scope=scope,count=0,ate_rmse_m=None,
                    rpe_1s_translation_rmse_m=None,rpe_1s_rotation_rmse_deg=None,rpe_1s_pairs=0,reason=result['reason']))
            report[scene] = result
            continue
        train, render = states['train'][0],states['own_source'][0]
        evidence = record_training_evidence(train,scene,seal['runtime'])
        run = Path(evidence['run'])
        source,_ = evaluation.journals(run,info['count'],'accepted')
        nontraining = sorted(set(range(info['count']))-set(evidence['training_frame_ids']))
        tracked = sorted(r['frame_id'] for r in source if r['status'] in evaluation.TRACKED)
        online_nt = sorted(set(nontraining)&set(tracked))
        rendered = states['own_source'][1] == 'complete'
        payload = read_json(render/'output/metrics.json') if rendered else {'frames':[]}
        reconstruction = {name:metric_scope(payload['frames'],ids) for name,ids in
            [('all',list(range(info['count']))),('own_nontraining',nontraining),('online_nontraining',online_nt)]}
        tr = evaluation.trajectory(run,info['count'],'accepted',tracked,online_nt)
        tr['scopes'] = {name:tr['scopes'][old] for name,old in [
            ('causal_online', 'causal_source_own'),('causal_online_nontraining','causal_source_common_online_nt'),
            ('filled_offline','source_filled_offline')]}
        result.update(status='complete' if rendered else 'unavailable',training=evidence,reconstruction=reconstruction,trajectory=tr,
            own_nontraining_frame_ids=nontraining,online_nontraining_frame_ids=online_nt,
            common_nontraining_definition='Single-arm batch: common NT equals this own-run complement; no multi-run comparison claimed.')
        if not rendered:
            result['reason'] = 'own-source render incomplete or invalid; successful tracking retained'
        write_json(train/'trajectory_report.json',tr)
        for scope, record in reconstruction.items():
            for metric in evaluation.METRICS:
                value = record.get('metrics',{}).get(metric,{})
                metrics.append(dict(scene=scene,support=scope,metric=metric,mean=value.get('mean'),coverage=value.get('coverage',0),
                    status=record['status'],reason=record.get('reason')))
        for scope, record in tr['scopes'].items():
            fixed = record.get('rpe_fixed_time',{})
            poses.append(dict(scene=scene,scope=scope,count=record.get('matched',len(record.get('frame_ids',[]))),
                ate_rmse_m=record.get('ate',{}).get('rmse_m'),rpe_1s_translation_rmse_m=fixed.get('translation_rmse_m'),
                rpe_1s_rotation_rmse_deg=fixed.get('rotation_rmse_deg'),rpe_1s_pairs=len(fixed.get('pairs',[])),
                reason=record.get('unavailable_reason') or ('no true 1s pairs' if not fixed.get('pairs') else None)))
        work.append(dict(scene=scene,**evidence['gaussians'],global_iteration=evidence['global_iteration'],
            bootstrap_effective=evidence['localization']['bootstrap']['effective'],ba_events=evidence['localization']['ba_weights']['event_count'],
            ba_conflict_events=evidence['localization']['ba_weights']['conflict_positive_events'],screen_only_removed=evidence['pruning']['screen_only_removed']))
        report[scene] = result
        complete += int(rendered)
    write_json(root/'summary.json',dict(source_head=seal['runtime']['head'],seed=43,complete_sequences=complete,total_sequences=len(SCENES),sequences=report))
    for name, rows, fields in [('reconstruction.csv',metrics,['scene','support','metric','mean','coverage','status','reason']),
            ('trajectory.csv',poses,['scene','scope','count','ate_rmse_m','rpe_1s_translation_rmse_m','rpe_1s_rotation_rmse_deg','rpe_1s_pairs','reason']),
            ('resources.csv',resources,['scene','stage','status','frame_count','task_class','returncode','seconds','peak_nvml_mib','attempt']),
            ('work_gaussians.csv',work,['scene','total','dynamic','static','global_iteration','bootstrap_effective','ba_events','ba_conflict_events','screen_only_removed'])]:
        write_csv(root/name,rows,fields)
    lines = ['| Sequence | Inputs | Status | PSNR raw | Own NT PSNR | Causal ATE m | Filled ATE m |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for scene,r in report.items():
        def number(value): return 'unavailable' if value is None else f'{value:.6f}'
        rec, tr = r.get('reconstruction',{}),r.get('trajectory',{}).get('scopes',{})
        lines.append(f"| {scene} | {r['frame_count']} | {r['status']} | "+' | '.join(number(v) for v in [
            rec.get('all',{}).get('metrics',{}).get('psnr_raw',{}).get('mean'),
            rec.get('own_nontraining',{}).get('metrics',{}).get('psnr_raw',{}).get('mean'),
            tr.get('causal_online',{}).get('ate',{}).get('rmse_m'),tr.get('filled_offline',{}).get('ate',{}).get('rmse_m')])+' |')
    (root/'sequence_table.md').write_text('\n'.join(lines)+'\n')
    verify_formal_seal(seal)
    verify_inputs(inputs,full=True)
    if any(live_owned(root).values()):
        raise RuntimeError('owned worker appeared during collection')
    successful_stages = sum(s['status']=='complete' for r in report.values() for s in r['stages'].values())
    receipt = dict(status='complete' if complete==len(SCENES) else 'incomplete',complete_sequences=complete,
        native_successful_stages=successful_stages,total_native_stages=2*len(SCENES),owned_live_groups=0,
        source_head=seal['runtime']['head'],collection_head=seal['runtime']['head'],
        source_seal_sha256=digest(root/'source_seal.json'),input_seal_sha256=digest(root/'input_seal.json'),
        summary_sha256=digest(root/'summary.json'))
    write_json(root/'completion_receipt.json',receipt)
    if require_complete and complete!=len(SCENES):
        raise RuntimeError(f'{complete}/{len(SCENES)} sequences complete; failures/unavailable metrics retained in summary.json')
    return receipt


def stage_budget(scene, kind, root):
    resource = resource_record(scene,config_validation(scene))
    budget = resource['train_budget_mib'] if kind=='train' else 6000
    seal_sha256 = digest(Path(root)/'source_seal.json')
    for path in (Path(root)/'jobs').rglob('worker_state.json'):
        if not (path.parent/'job.json').is_file():
            continue
        state, job = read_json(path),read_json(path.parent/'job.json')
        if (job.get('scene') != scene or job.get('kind') != kind
                or job.get('stage') != ('train' if kind=='train' else 'own_source')
                or job.get('resource') != resource
                or job.get('frame_count') != SCENES[scene]['count']
                or job.get('source_seal_sha256') != seal_sha256
                or worker_tools.attempt_status(path.parent) != 'complete'
                or worker_tools.failure_evidence(path.parent)):
            continue
        peak = state.get('peak_nvml_mib')
        if state.get('kind')==kind and isinstance(peak,(int,float)) and math.isfinite(peak) and peak>0:
            budget = max(budget,math.ceil(peak)+1024)
    return budget


def gpu_capacity(gpu):
    """Physical allocatable ceiling; current used/free memory cannot establish it."""
    if gpu not in GPUS:
        raise ValueError('physical GPU not permitted')
    try:
        row = subprocess.check_output(['nvidia-smi','-i',str(gpu),
            '--query-gpu=memory.total,memory.reserved','--format=csv,noheader,nounits'],text=True)
        total,reserved = [int(value.strip()) for value in row.strip().split(',')]
        return total-reserved if 0<=reserved<total else None
    except (OSError,subprocess.SubprocessError,ValueError):
        return None


def budget_feasibility(budget, capacities):
    known = [capacities.get(g) for g in GPUS]
    if any(isinstance(v,(int,float)) and math.isfinite(v) and v>=budget for v in known):
        status = 'possible'
    elif all(isinstance(v,(int,float)) and math.isfinite(v) and v>0 for v in known):
        status = 'unreachable'
    else:
        status = 'unknown'
    return dict(status=status,budget_mib=budget,physical_allocatable_mib=capacities,
        reason='budget exceeds total minus driver-reserved memory on every allowed GPU' if status=='unreachable'
        else 'physical capacity unknown; waiting' if status=='unknown' else 'current free-memory admission still required')


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'immutable seal differs: {path}')
    else:
        write_json(path,value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--collect-only',action='store_true')
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--expected-head')
    parser.add_argument('--native-gates',type=Path,default=NATIVE_GATES)
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--poll-seconds',type=float,default=10)
    args = parser.parse_args()
    resources = {scene:resource_record(scene,config_validation(scene)) for scene in SCENES}
    if not 0 < args.poll_seconds <= 60:
        parser.error('poll interval must be positive and <=60 seconds')
    if not args.run and not args.collect_only:
        print(json.dumps(dict(mode='dry-run',root=str(args.root),scenes=SCENES,native_inputs=sum(s['count'] for s in SCENES.values()),
            seed=43,train_stages=len(SCENES),render_stages=len(SCENES),policy=POLICY,resource=resources),indent=2))
        return
    if args.run and not args.expected_head:
        parser.error('--run requires --expected-head of reviewed committed source')
    if args.collect_only and not args.root.is_dir():
        parser.error('collection root does not exist')
    runtime = worker_tools.source_seal()
    if args.expected_head and runtime['head'] != args.expected_head:
        raise RuntimeError('HEAD differs from expected reviewed source')
    verify_base_source()
    native_gates(args.native_gates,runtime)
    seal = dict(schema='flow-droid.accepted-bonn-tum-seal.v1',runtime=runtime,
        native_gates=dict(path=str(args.native_gates.resolve()),sha256=digest(args.native_gates)),
        evaluation_weights=hybrid.evaluation_weight_seal(),protocol=POLICY,
        learned_priors=dict(path=str(LEARNED_PRIORS),sha256=digest(LEARNED_PRIORS)),
        manifest_sha256=digest(CONFIGS/'manifest.json'),resources=resources)
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/'controller.lock').open('a+') as lock:
        try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('another accepted batch controller owns this root')
        if args.collect_only:
            collect(args.root)
            return
        input_path = args.root/'input_seal.json'
        if not input_path.exists():
            write_json(input_path,input_seal())
        inputs = read_json(input_path)
        if set(inputs) != set(SCENES) or any(inputs[s]['frame_count']!=SCENES[s]['count'] for s in SCENES):
            raise RuntimeError('input seal identities/counts differ')
        seal['input_seal'] = dict(path=str(input_path.resolve()),sha256=digest(input_path))
        immutable_json(args.root/'source_seal.json',seal)
        retried = set()
        while True:
            verify_formal_seal(seal)
            verify_inputs(inputs)
            owned = live_owned(args.root)
            tasks, statuses = [],{}
            for scene in SCENES:
                for stage in ('train','own_source'):
                    attempt,status = status_for(args.root,scene,stage)
                    statuses[f'{scene}/{stage}'] = dict(status=status,attempt=str(attempt) if attempt else None)
                    if launchable(status,args.retry_failed) and (scene,stage) not in retried:
                        train,ts = status_for(args.root,scene,'train')
                        if stage=='train' or ts=='complete':
                            tasks.append((scene,stage,train))
            write_json(args.root/'controller_status.json',dict(updated_unix=time.time(),stages=statuses,owned=owned))
            if not tasks and not any(owned.values()):
                receipt = collect(args.root,require_complete=False)
                print(json.dumps(receipt,indent=2))
                if receipt['status']!='complete':
                    raise RuntimeError('batch ended with retained failures; explicit --retry-failed creates new attempts')
                return
            admissions, unreachable = {},0
            capacities = {gpu:gpu_capacity(gpu) for gpu in GPUS} if tasks else {}
            for scene,stage,train in tasks:
                kind = 'train' if stage=='train' else 'eval'
                count = SCENES[scene]['count']
                budget = stage_budget(scene,kind,args.root)
                feasibility = budget_feasibility(budget,capacities)
                admissions[f'{scene}/{stage}'] = dict(feasibility,frame_count=count,task_class=task_class(count))
                if feasibility['status']=='unreachable':
                    unreachable += 1
                    continue
                for gpu in GPUS:
                    if capacities.get(gpu) is None or budget>capacities[gpu]:
                        continue
                    # Re-read identities and free memory immediately before each admission.
                    owned = live_owned(args.root)
                    try:
                        uuid,free = worker_tools.gpu_uuid(gpu),worker_tools.gpu_free(gpu)
                    except (OSError,subprocess.SubprocessError,ValueError):
                        continue
                    decision = admission(gpu,count,kind,owned[gpu],free,uuid,budget)
                    if not decision['allowed']:
                        continue
                    verify_formal_seal(seal)
                    verify_inputs(inputs)
                    current,current_status = status_for(args.root,scene,stage)
                    if not launchable(current_status,args.retry_failed):
                        break
                    base = args.root/'jobs'/scene/stage
                    old = worker_tools.latest(base)
                    number = 1 if old is None else int(old.name.split('-')[-1])+1
                    attempt = base/f'attempt-{number:03d}'
                    job = dict(command=stage_command(attempt,scene,stage,train),gpu=gpu,gpu_uuid=uuid,kind=kind,
                        scene=scene,stage=stage,frame_count=count,task_class=task_class(count),budget_mib=budget,
                        resource=resources[scene],sample_seconds=5,admission=decision,
                        source_seal_sha256=digest(args.root/'source_seal.json'))
                    if stage!='train': job['source_run'] = str(train/'run'/scene)
                    worker_tools.start_job(base,job)
                    if old is not None: retried.add((scene,stage))
                    break
            write_json(args.root/'admission_status.json',dict(updated_unix=time.time(),
                source_seal_sha256=digest(args.root/'source_seal.json'),stages=admissions))
            if tasks and unreachable==len(tasks) and not any(live_owned(args.root).values()):
                receipt = collect(args.root,require_complete=False)
                print(json.dumps(receipt,indent=2))
                raise RuntimeError('remaining ready work exceeds physical GPU capacity; retained incomplete report')
            time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
