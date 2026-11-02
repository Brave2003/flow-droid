#!/usr/bin/env python3
"""Restart-aware 12-train/24-render hybrid matrix; dry-run unless --run."""
import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_localization_four_matrix as worker_tools
from scripts import evaluate_flow4d_hybrid_matrix as evaluation

SCENES = {'bonn_synchronous':332, 'bonn_synchronous2':358,
          'bonn_placing_nonobstructing_box2':677}
ARMS = ('accepted', 'flow_init', 'map_refine', 'combined')
RENDER_SCOPES = ('own_source', 'selected_online_mixed')
GPUS = (1,2,3)
CONFIGS = ROOT/'configs/flow_droid/hybrid_tracking_20261102'
DEFAULT_ROOT = Path('/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102')
PYTHON = worker_tools.PYTHON
can_admit = worker_tools.can_admit
digest = worker_tools.digest
write_json = worker_tools.write_json
ALLOWED_ADDITIONS = {'scripts/run_flow4d_hybrid_matrix.py', 'scripts/evaluate_flow4d_hybrid_matrix.py'}
COLLECTION_CONTROLLER = 'scripts/run_flow4d_hybrid_matrix.py'
COLLECTION_EVALUATOR = 'scripts/evaluate_flow4d_hybrid_matrix.py'
# One historical, collection-only exception; a new receipt cannot reseal a new batch.
COLLECTION_ORIGINAL_SEAL_SHA256 = '5c61eb2a6210fb9c9f1fed7cbe0497fde7360e05c9b7f4be834542dfaf675b29'
COLLECTION_ORIGINAL_INPUT_SEAL_SHA256 = 'c9414b1db0abd65b1ba3680e2e091bdcf2e95210bee337afafd60664bc683611'
COLLECTION_ORIGINAL_CONTROLLER_SHA256 = '9bfbf4d765a73119152b243538634e78fc29b97f3a4c72bf9d9a7afe8ccb02d2'
COLLECTION_ORIGINAL_EVALUATOR_SHA256 = 'fd03a05854d251ac65054a4b1594d17a00b2dc5da008b52c73810ef652cc2aac'
RENDER_MASKS = {'psnr_raw':'RGB positive and valid depth, per channel',
    'psnr_observed':'RGB positive and valid depth, per channel',
    'psnr_raw_full':'all RGB channels and pixels', 'psnr_observed_full':'all RGB channels and pixels',
    'ssim_raw':'full image','ssim_observed':'full image',
    'depth_l1_raw':'valid depth','depth_l1_expected':'valid depth','opacity_ge_0_5':'valid depth'}


def read_json(path):
    return json.loads(Path(path).read_text())


def config_validation(scene, arm):
    from src import config
    cfg = config.load_config(str(CONFIGS/f'{scene}__{arm}.yaml'))
    validate_config(cfg, scene, arm)
    return cfg


def validate_config(cfg, scene, arm):
    """Compare every effective choice to the accepted scene, modulo two switches/output."""
    from src import config
    if scene not in SCENES or arm not in ARMS:
        raise ValueError('unknown scene/arm')
    expected = config.load_config(str(ROOT/f'configs/flow_droid/accepted_20261102/{scene}.yaml'))
    expected['tracking']['localization_experiments']['flow_init'] = arm in ('flow_init','combined')
    expected['mapping']['flow4d']['causal_pose_iterations'] = 15 if arm in evaluation.REFINED_ARMS else 0
    actual, expected = copy.deepcopy(cfg), copy.deepcopy(expected)
    for value in (actual, expected):
        value.pop('inherit_from', None)
        value['data'].pop('output', None)
    if actual != expected:
        raise ValueError(f'effective controls/calibration/budget changed for {scene}/{arm}')


def stage_specs():
    return [(scene, arm, stage) for scene in SCENES for arm in ARMS
            for stage in ('train', *RENDER_SCOPES)]


def compare_gated_source(current, gated):
    """Harness-only commits may change HEAD, never any gated runtime dependency."""
    for name, value in gated['files'].items():
        if current['files'].get(name) != value:
            raise RuntimeError(f'formal source differs from passed native gate: {name}')
    additions = set(current['files']) - set(gated['files'])
    if not additions <= ALLOWED_ADDITIONS:
        raise RuntimeError(f'ungated runtime additions: {sorted(additions-ALLOWED_ADDITIONS)}')
    for key in ('native','weights','python'):
        if current[key] != gated[key]:
            raise RuntimeError(f'formal {key} differs from passed native gate')


def evaluation_weight_seal():
    """Pin LPIPS package/code/linear weights and the actual cached AlexNet backbone."""
    import torch
    spec = importlib.util.find_spec('lpips')
    if spec is None or spec.origin is None:
        raise RuntimeError('LPIPS package required for formal evaluation')
    package = Path(spec.origin).resolve().parent
    paths = [package/'weights/v0.1/alex.pth',
             Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth']
    paths += sorted(package.glob('*.py'))
    records = {}
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f'evaluation dependency missing: {path}')
        records[str(path.resolve())] = {'sha256':digest(path),'size':path.stat().st_size}
    return dict(lpips_version=importlib.metadata.version('lpips'),
        torch_version=importlib.metadata.version('torch'),
        torchvision_version=importlib.metadata.version('torchvision'), files=records)


def check_activation(source, selected, arm, require_positive=False):
    if arm in ('flow_init','combined'):
        flows = [r.get('flow_initialization') for r in source]
        if any(not isinstance(r,dict) or r.get('frame_id')!=i for i,r in enumerate(flows)):
            raise ValueError('flow initializer must record every input')
        if require_positive and not any(r.get('status')=='accepted' and r.get('seed_used')=='flow_init' for r in flows):
            raise ValueError('flow mechanism never activated')
    elif any('flow_initialization' in r for r in source):
        raise ValueError('flow work leaked into a disabled control')
    if require_positive and arm in evaluation.REFINED_ARMS:
        diagnostics = [r['refinement'] for r in selected]
        if not any(r['status']=='refined' and r['refinement'].get('updates',0)>0 for r in selected):
            raise ValueError('map refinement never selected an updated pose')
        for key in ('max_translation_gradient','max_rotation_gradient'):
            if not any(r.get(key,0)>0 for r in diagnostics):
                raise ValueError(f'no native {key}')


def validate_worker_receipt(state, job):
    if state.get('status')!='complete' or state.get('returncode')!=0 or state.get('failure_evidence'):
        raise ValueError('worker did not complete successfully')
    if any(state.get(k)!=job.get(k) for k in ('command','gpu','kind','gpu_uuid')):
        raise ValueError('worker actual command/GPU differs from launch')
    if state.get('gpu') not in GPUS or state.get('kind') not in ('train','eval'):
        raise ValueError('unauthorized worker GPU/kind')
    for key in ('supervisor_pid','worker_pid'):
        if type(state.get(key)) is not int or state[key]<=0 or not state.get(key.replace('_pid','_start')):
            raise ValueError('missing actual worker process identity')
    if state.get('pgid')!=state['supervisor_pid']:
        raise ValueError('worker must own a dedicated supervisor group')
    for key in ('started_unix','finished_unix','seconds'):
        if not isinstance(state.get(key),(int,float)) or not math.isfinite(state[key]) or state[key]<0:
            raise ValueError('missing actual worker timing receipt')
    if state['finished_unix']<state['started_unix']:
        raise ValueError('worker completion precedes start')


def validate_native_gates(path, runtime):
    receipt = read_json(path)
    if receipt.get('schema') != 'flow-droid.hybrid-native-gates.v1' or receipt.get('passed') is not True:
        raise ValueError('passed hybrid native gate receipt required')
    pin = receipt['gated_source_seal']
    if digest(pin['path']) != pin['sha256']:
        raise ValueError('gated source seal hash mismatch')
    gated = read_json(pin['path'])
    compare_gated_source(runtime, gated)
    if set(receipt['stages']) != {'flow_init','map_refine','combined'}:
        raise ValueError('exactly three native gates required')
    for arm, stage in receipt['stages'].items():
        if (stage.get('frame_count') != 160 or stage.get('final_refine_iterations') != 20
                or stage.get('complete') is not True or stage.get('owned_group_exited') is not True):
            raise ValueError('native gate budget/completion mismatch')
        attempt, run = Path(stage['attempt']), Path(stage['run'])
        if digest(attempt/'worker_state.json') != stage['worker_state_sha256']:
            raise ValueError('native worker state changed')
        if worker_tools.attempt_status(attempt) != 'complete' or worker_tools.failure_evidence(attempt):
            raise ValueError('native gate has no real successful closed worker')
        validate_worker_receipt(read_json(attempt/'worker_state.json'),read_json(attempt/'job.json'))
        if not worker_tools.verify_run(run, 160, 20):
            raise ValueError('native gate final artifacts incomplete')
        validate_refinement_records(run,20,160)
        source, selected = evaluation.journals(run,160,arm)
        for name in ('causal_metadata.json','flow4d/final_refine_manifest.json'):
            validate_provenance(read_json(run/name),gated)
        if selected is not None:
            validate_provenance(read_json(run/'refined_metadata.json'),gated)
        check_activation(source,selected,arm,require_positive=True)
        activation = stage['activation']
        keys = []
        if arm in ('flow_init','combined'):
            keys += ['flow_attempts','flow_accepted','candidate_seed_uses','scratch_seed_uses']
        if arm in evaluation.REFINED_ARMS:
            keys += ['refined_inputs','updated_inputs','completed_15step_inputs',
                     'max_translation_gradient','max_rotation_gradient']
            if any(activation.get(k)!=0 for k in ('horizon_violations','source_mismatches','fallback_mismatches')):
                raise ValueError('native causal provenance violation')
        if any(not isinstance(activation.get(k),(int,float)) or not math.isfinite(activation[k]) or activation[k]<=0 for k in keys):
            raise ValueError('native gate missing actual nonzero mechanism activation')
    invariance = receipt['invariance']
    for key in ('passed','frozen_map_invariant','optimizer_invariant','native_camera_gradient_nonzero','owned_group_exited'):
        if invariance.get(key) is not True:
            raise ValueError(f'native invariance evidence missing: {key}')
    if digest(invariance['receipt_path']) != invariance['receipt_sha256']:
        raise ValueError('native invariance receipt changed')
    return receipt


def input_seal():
    from src.utils.datasets import get_dataset
    scenes = {}
    for scene, count in SCENES.items():
        cfg = config_validation(scene,'accepted')
        cfg['save_gt_poses'] = False
        reader = get_dataset(cfg,device='cpu',rectify_depth=True)
        if len(reader) != count:
            raise ValueError('reader frame count mismatch')
        folder = Path(cfg['data']['input_folder'])
        paths = [folder/n for n in ('rgb.txt','depth.txt','groundtruth.txt')]
        paths += [Path(p) for p in (*reader.color_paths,*reader.depth_paths)]
        files = {}
        for path in {p.resolve() for p in paths}:
            stat = path.stat()
            files[str(path)] = dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=digest(path))
        scenes[scene] = dict(frame_count=count,files=files,
            associated_rgb_paths=[str(Path(p).resolve()) for p in reader.color_paths],
            associated_depth_paths=[str(Path(p).resolve()) for p in reader.depth_paths])
    return scenes


def verify_inputs(inputs, full=False):
    worker_tools.verify_input_stats(inputs)
    if full:
        for scene in inputs.values():
            for path, pin in scene['files'].items():
                if digest(path) != pin['sha256']:
                    raise RuntimeError(f'input hash changed: {path}')


def verify_formal_seal(seal):
    worker_tools.verify_seal(seal['runtime'])
    verify_evaluation_dependencies(seal)


def verify_evaluation_dependencies(seal):
    if evaluation_weight_seal() != seal['evaluation_weights']:
        raise RuntimeError('evaluation package/weights changed after seal')
    pin = seal['native_gates']
    if digest(pin['path']) != pin['sha256']:
        raise RuntimeError('native gate receipt changed after seal')


def verify_collection_seal(root, seal, compatibility=None):
    if compatibility is None:
        verify_formal_seal(seal)
        return dict(collection_head=seal['runtime']['head'])
    path, expected_hash = compatibility
    path, root = Path(path), Path(root)
    if digest(path)!=expected_hash:
        raise RuntimeError('collection compatibility receipt hash mismatch')
    receipt = read_json(path)
    original = seal['runtime']
    if (receipt.get('schema')!='flow-droid.hybrid-collection-compatibility.v1'
            or receipt.get('worktree')!=str(ROOT.resolve())
            or receipt.get('artifact_root')!=str(root.resolve())
            or receipt.get('original_head')!=original['head']
            or receipt.get('source_seal_sha256')!=COLLECTION_ORIGINAL_SEAL_SHA256
            or digest(root/'source_seal.json')!=COLLECTION_ORIGINAL_SEAL_SHA256
            or read_json(root/'source_seal.json')!=seal
            or receipt.get('input_seal_sha256')!=COLLECTION_ORIGINAL_INPUT_SEAL_SHA256
            or digest(root/'input_seal.json')!=COLLECTION_ORIGINAL_INPUT_SEAL_SHA256
            or receipt.get('original_controller_sha256')!=COLLECTION_ORIGINAL_CONTROLLER_SHA256
            or original['files'].get(COLLECTION_CONTROLLER)!=COLLECTION_ORIGINAL_CONTROLLER_SHA256
            or receipt.get('original_evaluator_sha256')!=COLLECTION_ORIGINAL_EVALUATOR_SHA256
            or original['files'].get(COLLECTION_EVALUATOR)!=COLLECTION_ORIGINAL_EVALUATOR_SHA256):
        raise RuntimeError('collection compatibility does not match original sealed batch')
    review = receipt['independent_review']
    if digest(review['path'])!=review['sha256']:
        raise RuntimeError('independent collection review changed')
    commit = receipt['reviewed_commit']
    if not isinstance(commit,str) or len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):
        raise RuntimeError('invalid reviewed controller commit')
    current = worker_tools.source_seal()  # Includes the unchanged global clean-worktree guard.
    expected = copy.deepcopy(original)
    expected['head'] = current['head']
    expected['files'][COLLECTION_CONTROLLER] = receipt['reviewed_controller_sha256']
    expected['files'][COLLECTION_EVALUATOR] = receipt['reviewed_evaluator_sha256']
    if current!=expected:
        raise RuntimeError('collection runtime differs beyond reviewed harness files')
    try:
        subprocess.check_call(['git','merge-base','--is-ancestor',commit,current['head']],
                              cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        names = subprocess.check_output(['git','ls-tree','-r','-z','--name-only',commit],cwd=ROOT).decode().split('\0')
        names = {n for n in names if n and (n.startswith(('src/','scripts/','configs/')) or n=='run.py')}
        if names!=set(expected['files']):
            raise RuntimeError('reviewed commit runtime file set differs from original seal')
        for name in names:
            data = subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=ROOT)
            if hashlib.sha256(data).hexdigest()!=expected['files'][name]:
                raise RuntimeError(f'reviewed commit runtime bytes mismatch: {name}')
    except subprocess.CalledProcessError as exc:
        raise RuntimeError('reviewed controller commit is unavailable or not an ancestor of HEAD') from exc
    verify_evaluation_dependencies(seal)
    return dict(collection_head=current['head'],collection_compatibility=dict(
        path=str(path.resolve()),sha256=expected_hash,reviewed_commit=commit,
        independent_review=review))


def live_owned(root):
    """Charge live formal AND centrally owned preflight groups, including orphans."""
    owned, seen = {g:[] for g in GPUS}, set()
    for name in ('worker_state.json','launch.json'):
        for path in Path(root).rglob(name):
            attempt = path.parent
            identity_path = attempt/'worker_state.json'
            if not identity_path.exists():
                identity_path = attempt/'launch.json'
            identity = read_json(identity_path)
            if identity.get('pgid') in seen:
                continue
            if worker_tools.attempt_status(attempt) in ('running','orphaned'):
                gpu = identity.get('gpu')
                if gpu not in GPUS:
                    raise RuntimeError('centrally owned live task has unauthorized/unknown GPU')
                kind = identity.get('kind')
                if kind is None and (attempt/'job.json').exists():
                    kind = read_json(attempt/'job.json').get('kind')
                # Unknown preflight work conservatively occupies a training slot.
                owned[gpu].append('eval' if kind=='eval' else 'train')
                seen.add(identity.get('pgid'))
    return owned


def admission_limits(root, gates, train_requested, eval_requested):
    limits = {'train':train_requested,'eval':eval_requested}
    paths = [Path(stage['attempt'])/'worker_state.json' for stage in gates['stages'].values()]
    paths += list((Path(root)/'jobs').rglob('worker_state.json'))
    for path in paths:
        state = read_json(path)
        peak, kind = state.get('peak_nvml_mib'),state.get('kind')
        if kind in limits and isinstance(peak,(int,float)) and math.isfinite(peak) and peak>0:
            limits[kind] = max(limits[kind],math.ceil(peak)+1024)
    return limits


def verify_training(run, scene, arm, count=None, final=4500):
    from src import config
    count = SCENES[scene] if count is None else count
    if not worker_tools.verify_run(run,count,final):
        raise ValueError('training artifacts/final refinement incomplete')
    validate_refinement_records(run,final,count)
    validate_config(config.load_config(str(Path(run)/'cfg.yaml')),scene,arm)
    source, selected = evaluation.journals(run,count,arm)
    check_activation(source,selected,arm)
    return source, selected


def validate_refinement_records(run, iterations, count):
    records = evaluation.read_rows(Path(run)/'flow4d/refinement.jsonl')
    if [r.get('iteration') for r in records]!=list(range(1,iterations+1)):
        raise ValueError('actual refinement iteration coverage incomplete')
    for row in records:
        if any(not isinstance(row.get(k),(int,float)) or not math.isfinite(row[k]) or row[k]<0
               for k in ('objective','seconds','gaussians')):
            raise ValueError('invalid refinement objective/time/count')
        if not row.get('frame_ids') or any(type(i) is not int or not 0<=i<count for i in row['frame_ids']):
            raise ValueError('invalid actual refinement support')
    return records


def validate_provenance(metadata, runtime):
    if metadata.get('commit',metadata.get('source_commit')) != runtime['head']:
        raise ValueError('run source commit differs from sealed runtime')
    hashes = metadata.get('source_hashes')
    if not hashes or any(runtime['files'].get(name)!=value for name,value in hashes.items()):
        raise ValueError('run source hashes differ from sealed runtime')
    if metadata.get('ground_truth_used',False):
        raise ValueError('ground truth used by online tracking')


def record_training_evidence(attempt, scene, arm):
    run = Path(attempt)/'run'/scene
    source, selected = verify_training(run,scene,arm)
    model = run/'flow4d/flow4d_map.pt'
    existing = Path(attempt)/'training_evidence.json'
    if existing.exists():
        evidence = read_json(existing)
        if any(digest(pin['path']) != pin['sha256'] for pin in evidence['pins'].values()):
            raise ValueError('completed training evidence input changed')
        return evidence
    checkpoint = evaluation.load_checkpoint(model)
    if int(checkpoint['nframes']) != SCENES[scene] or not checkpoint.get('refinement_completed'):
        raise ValueError('checkpoint horizon/refinement incomplete')
    nodes = [int(i) for i in checkpoint['kf_list']]
    if not nodes or len(set(nodes))!=len(nodes) or any(i<0 or i>=SCENES[scene] for i in nodes):
        raise ValueError('invalid actual training node IDs')
    manifest = read_json(run/'flow4d/final_refine_manifest.json')
    if manifest.get('seed')!=43 or sorted(manifest.get('training_frame_ids',[]))!=sorted(nodes):
        raise ValueError('final refinement seed/nodes differ from checkpoint')
    dynamic = checkpoint['state']['dygs'].bool()
    total, dy = int(dynamic.numel()), int(dynamic.sum().item())
    names = ['cfg.yaml','traj/est_poses_full.txt','causal_trajectory.jsonl','causal_metadata.json',
             'flow4d/flow4d_map.pt','flow4d/final_refine_manifest.json','flow4d/refinement.jsonl',
             'flow4d/mapping.jsonl','flow4d/refinement_work.json']
    if selected is not None:
        names += ['refined_trajectory.jsonl','refined_metadata.json']
    evidence = dict(run=str(run.resolve()),scene=scene,arm=arm,
        pins={n:{'path':str((run/n).resolve()),'sha256':digest(run/n)} for n in names},
        training_frame_ids=nodes, gaussians=dict(total=total,dynamic=dy,static=total-dy),
        global_iteration=int(checkpoint['global_iteration']),
        activation=evaluation.activation(source,selected),
        final_refine_manifest=read_json(run/'flow4d/final_refine_manifest.json'),
        work={p.name:read_json(p) for p in (run/'flow4d').glob('*work*.json')},
        online_mapping=summarize_mapping(evaluation.read_rows(run/'flow4d/mapping.jsonl')),
        worker_state=read_json(Path(attempt)/'worker_state.json'),
        note='Work journal counts are reported evidence; sampled owned NVML peak and concurrent worker wall are not isolated real-time claims.')
    write_json(existing,evidence)
    return evidence


def summarize_mapping(records):
    if not records:
        raise ValueError('online mapping work journal is empty')
    counts = {}
    phases = {}
    for record in records:
        for key,value in record.get('work',{}).get('counts',{}).items():
            counts[key] = counts.get(key,0)+value
        for phase in record.get('work',{}).get('phases',[]):
            group = phases.setdefault(phase['name'],dict(cuda_ms=0.,host_seconds=0.,count=0))
            group['cuda_ms'] += phase['cuda_ms']
            group['host_seconds'] += phase['host_seconds']
            group['count'] += 1
    return dict(events=len(records),iterations=sum(r['iterations'] for r in records),
        recorded_births=sum(r['born'] for r in records),work_counts=counts,work_phases=phases,
        distributions={key:evaluation.distribution([r.get(key) for r in records]) for key in
            ('iterations','born','static_count','dynamic_count','seconds')},
        interpretation='Journal-reported mapping work; no independent optimizer-step trace claimed')


def validate_adapter(adapter, run, arm, count):
    adapter, run = Path(adapter), Path(run)
    manifest = read_json(adapter/'adapter_manifest.json')
    if (manifest.get('scope')!='selected_online_mixed' or manifest.get('arm')!=arm
            or manifest.get('run')!=str(run.resolve()) or manifest.get('frame_count')!=count
            or manifest.get('ground_truth_used') is not False):
        raise ValueError('mixed camera adapter identity mismatch')
    for key, path in [('trajectory_sha256',adapter/'traj/est_poses_full.txt'),
                      ('origins_sha256',adapter/'pose_origins.jsonl'), ('config_sha256',adapter/'cfg.yaml')]:
        if digest(path)!=manifest.get(key):
            raise ValueError('mixed adapter changed')
    if digest(adapter/'cfg.yaml') != digest(run/'cfg.yaml'):
        raise ValueError('mixed adapter must use own config')
    for name, pin in manifest['inputs'].items():
        if Path(pin['path']).resolve()!=(run/name).resolve() or digest(run/name)!=pin['sha256']:
            raise ValueError('mixed input provenance changed')
    source, selected = evaluation.journals(run,count,arm)
    ids, full = evaluation.load_registered_tum(run/'traj/est_poses_full.txt',index_column=True)
    if ids.tolist()!=list(range(count)):
        raise ValueError('own offline fill IDs incomplete')
    poses, origins = evaluation.selected_cameras(source,selected,full,arm)
    # Compare the render representation produced by make_adapter's TUM codec.
    # Raw journal/source/fallback checks above retain their original tolerance.
    import numpy as np
    from scipy.spatial.transform import Rotation
    poses = np.asarray(poses,dtype=float).copy()
    poses[:,:3,:3] = Rotation.from_quat(Rotation.from_matrix(poses[:,:3,:3]).as_quat()).as_matrix()
    a_ids, actual = evaluation.load_registered_tum(adapter/'traj/est_poses_full.txt',index_column=True)
    if a_ids.tolist()!=list(range(count)) or not evaluation.same_pose(actual,poses):
        raise ValueError('mixed camera table does not match immutable online journals')
    if evaluation.read_rows(adapter/'pose_origins.jsonl') != origins:
        raise ValueError('mixed pose origin audit mismatch')
    return manifest


def require_own_run(root, scene, arm, run):
    train = worker_tools.latest(Path(root)/'jobs'/scene/arm/'train')
    if train is None or Path(run).resolve()!=(train/'run'/scene).resolve():
        raise ValueError('render checkpoint/cameras must belong to own latest training run')


def validate_render_payload(payload, count, nodes, pins):
    if (payload.get('pose_source')!='source' or payload.get('frame_count')!=count
            or payload.get('evaluated_frame_ids')!=list(range(count))
            or sorted(payload.get('training_frame_ids',[]))!=sorted(nodes)
            or payload.get('hashes')!=pins or payload.get('metric_masks')!=RENDER_MASKS
            or payload.get('lpips')!='alexnet, full image'):
        raise ValueError('render source/support/hash/mask/LPIPS receipt mismatch')
    all_metrics = evaluation.aggregate(payload['frames'],list(range(count)))
    if any(type(r.get('training')) is not bool or r['training']!=(r['frame_id'] in nodes) for r in payload['frames']):
        raise ValueError('render training masks differ from actual checkpoint nodes')
    nt = sorted(set(range(count))-set(nodes))
    groups = [('mean_all',all_metrics)]
    if nt:
        groups.append(('mean_nontraining',evaluation.aggregate(payload['frames'],nt)))
    for name, metrics in groups:
        for key,value in metrics.items():
            recorded = payload.get(name,{}).get(key)
            if not isinstance(recorded,(int,float)) or not math.isclose(recorded,value['mean'],rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError('render reported mean differs from frame records')


def stage_valid(attempt, scene, arm, stage):
    try:
        attempt = Path(attempt)
        if worker_tools.failure_evidence(attempt):
            return False
        seal_path = attempt.parents[4]/'source_seal.json'
        seal = read_json(seal_path)
        job = read_json(attempt/'job.json')
        validate_worker_receipt(read_json(attempt/'worker_state.json'),job)
        if (job.get('scene')!=scene or job.get('arm')!=arm or job.get('stage')!=stage
                or job.get('source_seal_sha256')!=digest(seal_path)):
            return False
        if stage=='train':
            run = attempt/'run'/scene
            for name in ('causal_metadata.json','flow4d/final_refine_manifest.json'):
                validate_provenance(read_json(run/name),seal['runtime'])
            if arm in evaluation.REFINED_ARMS:
                validate_provenance(read_json(run/'refined_metadata.json'),seal['runtime'])
            if job.get('command')!=stage_command(attempt,scene,arm,stage,None):
                return False
            record_training_evidence(attempt,scene,arm)
            return True
        run = Path(job['source_run'])
        require_own_run(attempt.parents[4],scene,arm,run)
        if job.get('command')!=stage_command(attempt,scene,arm,stage,run.parent.parent):
            return False
        source = run
        if stage=='selected_online_mixed':
            source = attempt/'adapter'
            validate_adapter(source,run,arm,SCENES[scene])
        payload = read_json(attempt/'output/metrics.json')
        expected = {'checkpoint':digest(run/'flow4d/flow4d_map.pt'),
                    'effective_config':digest(source/'cfg.yaml'),
                    'trajectory':digest(source/'traj/est_poses_full.txt'),
                    'evaluator':digest(ROOT/'scripts/evaluate_full_sequence.py')}
        evidence = read_json(run.parent.parent/'training_evidence.json')
        validate_render_payload(payload,SCENES[scene],evidence['training_frame_ids'],expected)
        return True
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return False


def status_for(root, scene, arm, stage):
    base = Path(root)/'jobs'/scene/arm/stage
    attempt = worker_tools.latest(base)
    status = 'pending' if attempt is None else worker_tools.attempt_status(
        attempt,lambda:stage_valid(attempt,scene,arm,stage))
    return attempt,status


def require_complete_matrix(root, compatibility=None, created_links=None):
    root = Path(root)
    seal, inputs = read_json(root/'source_seal.json'),read_json(root/'input_seal.json')
    verify_collection_seal(root,seal,compatibility); verify_inputs(inputs,full=True)
    missing_links = []
    for scene, arm, stage in stage_specs():
        attempt,status = status_for(root,scene,arm,stage)
        if status!='complete':
            raise RuntimeError(f'{scene}/{arm}/{stage} is {status}, not complete')
        link = root/'evaluation'/scene/arm/('training' if stage=='train' else stage)
        target = attempt if stage=='train' else attempt/'output'
        if compatibility is not None and not link.is_symlink() and not link.exists():
            missing_links.append((target,link))
        elif not link.is_symlink() or link.resolve()!=target.resolve():
            raise RuntimeError('completed output link does not match actual latest attempt')
    if any(live_owned(root).values()):
        raise RuntimeError('centrally owned descendants still live at collection')
    # No derived link is added until every real stage and existing link passed.
    for target,link in missing_links:
        worker_tools.link_result(target,link)
        if created_links is not None:
            created_links.append(dict(path=str(link),target=str(target.resolve())))
    return seal,inputs


def collect_complete(root, compatibility=None):
    created_links = []
    if compatibility is None:
        seal,inputs = require_complete_matrix(root)
    else:
        seal,inputs = require_complete_matrix(root,compatibility,created_links)
    evaluation.collect(root,compatibility=compatibility)
    collection = verify_collection_seal(root,seal,compatibility); verify_inputs(inputs,full=True)
    if compatibility is not None:
        collection['created_evaluation_links'] = created_links
    write_json(Path(root)/'completion_receipt.json',dict(status='complete',
        train_stages=12,render_stages=24,real_successful_exits=36,owned_live_groups=0,
        source_seal_sha256=digest(Path(root)/'source_seal.json'),
        input_seal_sha256=digest(Path(root)/'input_seal.json'),
        summary_sha256=digest(Path(root)/'matrix_summary.json'),**collection))


def stage_command(attempt, scene, arm, stage, train):
    attempt = Path(attempt)
    if stage=='train':
        return [PYTHON,'run.py','--config',str(CONFIGS/f'{scene}__{arm}.yaml'),
                '--seed','43','--output',str(attempt/'run')]
    run = Path(train)/'run'/scene
    if stage=='selected_online_mixed':
        return [PYTHON,str(Path(__file__).resolve()),'--prepare-eval',str(run),
                str(attempt/'adapter'),arm,str(SCENES[scene]),str(attempt/'output')]
    return [PYTHON,'scripts/evaluate_full_sequence.py','--checkpoint',str(run/'flow4d/flow4d_map.pt'),
            '--source-run',str(run),'--output',str(attempt/'output'),'--device','cuda:0']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--collect',action='store_true')
    parser.add_argument('--collection-compatibility',type=Path)
    parser.add_argument('--collection-compatibility-sha256')
    parser.add_argument('--expected-head')
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--native-gates',type=Path)
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--train-min-mib',type=int,default=18000)
    parser.add_argument('--eval-min-mib',type=int,default=6000)
    parser.add_argument('--poll-seconds',type=float,default=10)
    args = parser.parse_args()
    compatibility = None
    if args.collection_compatibility is not None or args.collection_compatibility_sha256 is not None:
        if not args.collect or args.collection_compatibility is None or not args.collection_compatibility_sha256:
            parser.error('collection compatibility requires --collect and both receipt path and SHA256 pin')
        compatibility = (args.collection_compatibility,args.collection_compatibility_sha256)
    for scene in SCENES:
        for arm in ARMS:
            config_validation(scene,arm)
    if args.train_min_mib<1 or args.eval_min_mib<1 or not 0<args.poll_seconds<=60:
        parser.error('positive memory thresholds and poll seconds <=60 required')
    if not args.run and not args.collect:
        print(json.dumps(dict(mode='dry-run',scenes=SCENES,arms=ARMS,seed=43,gpus=GPUS,
            root=str(args.root),train_stages=12,render_stages=24,render_scopes=RENDER_SCOPES,
            train_min_mib=args.train_min_mib,eval_min_mib=args.eval_min_mib,
            admission='at most one training plus one evaluation per GPU, measured free memory required'),indent=2))
        return
    if args.collect:
        lock = (args.root/'controller.lock').open('a+')
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another hybrid controller owns this output root')
        collect_complete(args.root,compatibility)
        return
    if not args.expected_head:
        parser.error('--run requires --expected-head of reviewed committed clean source')
    # Gate all launch dependencies before querying GPUs or creating a formal attempt.
    runtime = worker_tools.source_seal()
    if runtime['head']!=args.expected_head:
        parser.error('HEAD differs from explicit expected HEAD')
    gates = args.native_gates or args.root/'preflight/native_gates_receipt.json'
    gate_receipt = validate_native_gates(gates,runtime)
    seal = dict(schema='flow-droid.hybrid-matrix-seal.v1',runtime=runtime,
                evaluation_weights=evaluation_weight_seal(),
                native_gates=dict(path=str(gates.resolve()),sha256=digest(gates)))
    args.root.mkdir(parents=True,exist_ok=True)
    lock = (args.root/'controller.lock').open('a+')
    try:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('another hybrid controller owns this output root')
    for name, value in [('source_seal.json',seal),('input_seal.json',input_seal())]:
        path = args.root/name
        if path.exists() and read_json(path)!=value:
            raise RuntimeError(f'{name} differs from existing immutable matrix seal')
        if not path.exists():
            write_json(path,value)
    inputs = read_json(args.root/'input_seal.json')
    retried, last_start = set(),{g:time.time() for g in GPUS}
    while True:
        verify_formal_seal(seal); verify_inputs(inputs)
        owned, tasks, complete = live_owned(args.root),[],0
        limits = admission_limits(args.root,gate_receipt,args.train_min_mib,args.eval_min_mib)
        statuses = {}
        for scene,arm,stage in stage_specs():
            attempt,status = status_for(args.root,scene,arm,stage)
            statuses[f'{scene}/{arm}/{stage}'] = dict(status=status,attempt=str(attempt) if attempt else None)
            if status=='complete':
                complete += 1
                worker_tools.link_result(attempt if stage=='train' else attempt/'output',
                    args.root/'evaluation'/scene/arm/('training' if stage=='train' else stage))
            elif status=='pending' or (args.retry_failed and (scene,arm,stage) not in retried and status in ('failed','invalid','interrupted')):
                train, ts = status_for(args.root,scene,arm,'train')
                if stage=='train' or ts=='complete':
                    tasks.append((scene,arm,stage,train))
        write_json(args.root/'controller_status.json',dict(updated_unix=time.time(),complete=complete,
            total=36,owned=owned,admission_free_reserve_mib=limits,stages=statuses))
        if complete==36:
            collect_complete(args.root)
            print('hybrid matrix complete: 12 training + 24 rendering stages with real exits')
            return
        for scene,arm,stage,train in tasks:
            category = 'train' if stage=='train' else 'eval'
            chosen = None
            for gpu in GPUS:
                if time.time()-last_start[gpu]<60:
                    continue
                free = worker_tools.gpu_free(gpu)
                if can_admit(gpu,category,owned[gpu],free,limits['train'],limits['eval']):
                    chosen = gpu
                    break
            if chosen is None:
                continue
            verify_formal_seal(seal); verify_inputs(inputs)
            base = args.root/'jobs'/scene/arm/stage
            previous = worker_tools.latest(base)
            number = 1 if previous is None else int(previous.name.split('-')[-1])+1
            attempt = base/f'attempt-{number:03d}'
            job = dict(command=stage_command(attempt,scene,arm,stage,train),gpu=chosen,
                gpu_uuid=worker_tools.gpu_uuid(chosen),kind=category,sample_seconds=5,
                scene=scene,arm=arm,stage=stage,
                admission=dict(measured_free_mib=free,required_free_mib=limits[category],
                               owned_before=owned[chosen],policy='one train plus one eval, <=2 per physical GPU'),
                source_seal_sha256=digest(args.root/'source_seal.json'))
            if train is not None:
                job['source_run'] = str(train/'run'/scene)
            worker_tools.start_job(base,job)
            if previous is not None:
                retried.add((scene,arm,stage))
            owned[chosen].append(category)
            last_start[chosen] = time.time()
        if not tasks and not any(owned.values()):
            raise RuntimeError('matrix blocked by incomplete/failed stages; inspect retained attempts and use --retry-failed')
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--prepare-eval':
        if any(arg.startswith('--collection-compatibility') for arg in sys.argv[2:]):
            raise SystemExit('collection compatibility unavailable to --prepare-eval')
        run,adapter,arm,count,out = sys.argv[2:]
        evaluation.make_adapter(Path(run),Path(adapter),arm,int(count))
        os.execv(PYTHON,[PYTHON,'scripts/evaluate_full_sequence.py','--checkpoint',str(Path(run)/'flow4d/flow4d_map.pt'),
            '--source-run',adapter,'--output',out,'--device','cuda:0'])
    else:
        main()
