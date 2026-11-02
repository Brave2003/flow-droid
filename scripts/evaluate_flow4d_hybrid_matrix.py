#!/usr/bin/env python3
"""Four-arm causal camera adapters and read-only full-matrix evaluation."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_localization_matrix import (
    METRICS, common_nt, load_checkpoint, node_trajectories, pose_report,
    reader_timestamps, sha)
from src.flow_droid.evaluation.gt_normalization import CONVENTION, normalize_gt
from src.flow_droid.evaluation.run_report import load_registered_tum
from src.flow_droid.evaluation.trajectory import validate_poses

SCENES = {'bonn_synchronous':332, 'bonn_synchronous2':358,
          'bonn_placing_nonobstructing_box2':677}
ARMS = ('accepted', 'flow_init', 'map_refine', 'combined')
REFINED_ARMS = ('map_refine', 'combined')
RENDER_SCOPES = ('own_source', 'selected_online_mixed')
TRACKED = ('tracked_local', 'tracked_keyframe')


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_json(path, data):
    from scripts.run_localization_four_matrix import write_json as atomic_write
    atomic_write(path, data)


def validate_source(rows, count):
    if not isinstance(rows,list) or any(not isinstance(row,dict) or type(row.get('frame_id')) is not int for row in rows):
        raise ValueError('causal rows must have integer input IDs')
    if [row.get('frame_id') for row in rows] != list(range(count)):
        raise ValueError('causal journal must cover inputs once in order')
    for row in rows:
        tracked = row.get('status') in TRACKED
        if row.get('status') not in (*TRACKED, 'warmup', 'failed'):
            raise ValueError('unknown source status')
        if tracked != (row.get('c2w') is not None):
            raise ValueError('only tracked sources may have a pose')
        if tracked:
            validate_poses(np.asarray(row['c2w'], dtype=float)[None])
        if any(type(ref) is not int or not 0 <= ref < row['frame_id'] for ref in row.get('references', [])):
            raise ValueError('source references must be past input IDs')
        seconds = row.get('tracking_seconds')
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid source tracking time')
    return rows


def same_pose(a, b):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-7)


def validate_refined(rows, source):
    if not isinstance(rows,list) or any(not isinstance(row,dict) or type(row.get('frame_id')) is not int for row in rows):
        raise ValueError('refined rows must have integer input IDs')
    if [row.get('frame_id') for row in rows] != list(range(len(source))):
        raise ValueError('refined journal must cover inputs once in order')
    required = {'source_status', 'status', 'source_c2w', 'c2w',
                'map_information_horizon', 'map_version', 'available_frame_id', 'refinement'}
    for row, original in zip(rows, source):
        frame = original['frame_id']
        if not required <= row.keys() or row['source_status'] != original['status']:
            raise ValueError('refined source status/schema mismatch')
        if type(row['available_frame_id']) is not int or row['available_frame_id'] != frame:
            raise ValueError('refinement must be available at its own input')
        horizon = row['map_information_horizon']
        if horizon is not None and (type(horizon) is not int or not 0 <= horizon < frame):
            raise ValueError('map information horizon is not strictly past')
        if type(row['map_version']) is not int or row['map_version'] < 0:
            raise ValueError('invalid map version')
        diagnostic = row['refinement']
        if not isinstance(diagnostic,dict):
            raise ValueError('refinement diagnostic must be an object')
        observation = diagnostic.get('max_observation_frame')
        if observation is not None and (type(observation) is not int or horizon is None
                or not 0<=observation<=horizon or observation>=frame):
            raise ValueError('map observations exceed strict past information horizon')
        if original['status'] not in TRACKED:
            if row['source_c2w'] is not None or row['c2w'] is not None or row['status'] != original['status']:
                raise ValueError('untracked refined input has fabricated pose/status')
            continue
        if row['source_c2w'] is None or not same_pose(row['source_c2w'], original['c2w']):
            raise ValueError('refined original source pose mismatch')
        if row['c2w'] is None:
            raise ValueError('tracked refined input has no selected pose')
        validate_poses(np.asarray(row['c2w'], dtype=float)[None])
        if row['status'] == 'fallback':
            if not diagnostic.get('fallback') or not same_pose(row['c2w'], original['c2w']):
                raise ValueError('fallback must explicitly select original causal source')
            if diagnostic.get('source_selected') is not True:
                raise ValueError('fallback must retain source selection provenance')
        elif row['status'] == 'refined':
            if (horizon is None or row['map_version'] < 1 or diagnostic.get('fallback') is not None
                    or diagnostic.get('status') not in ('optimized', 'unchanged')
                    or diagnostic.get('source_selected') is not False):
                raise ValueError('invalid refined solve provenance')
        else:
            raise ValueError('tracked input must be refined or explicit source fallback')
    return rows


def journals(run, count, arm):
    run = Path(run)
    source = validate_source(read_rows(run/'causal_trajectory.jsonl'), count)
    metadata = read_json(run/'causal_metadata.json')
    if metadata.get('status') != 'complete' or metadata.get('ground_truth_used', False):
        raise ValueError('source journal incomplete or used GT')
    selected = None
    if arm in REFINED_ARMS:
        selected = validate_refined(read_rows(run/'refined_trajectory.jsonl'), source)
        metadata = read_json(run/'refined_metadata.json')
        if (metadata.get('status') != 'complete' or metadata.get('total_records') != count
                or metadata.get('expected_inputs') != count
                or metadata.get('completion_scope') != 'online_per_input_journal_only'
                or metadata.get('ground_truth_used') is not False
                or metadata.get('counts') != dict(Counter(r['status'] for r in selected))):
            raise ValueError('refined completion metadata/coverage mismatch')
    return source, selected


def selected_cameras(source, refined, offline, arm):
    if arm not in ARMS:
        raise ValueError('unknown hybrid arm')
    offline = validate_poses(np.asarray(offline, dtype=float))
    validate_source(source, len(offline))
    if arm in REFINED_ARMS:
        if refined is None:
            raise ValueError('required refined journal missing')
        validate_refined(refined, source)
    elif refined is not None:
        raise ValueError('control arm must use its causal source')
    poses, origins = [], []
    for frame, row in enumerate(source):
        origin = 'own_offline_fill_nononline'
        camera = offline[frame]
        status = None
        if row['status'] in TRACKED:
            camera, origin = row['c2w'], 'immutable_causal_source'
            if refined is not None:
                result = refined[frame]
                camera, status = result['c2w'], result['status']
                origin = 'selected_refined' if status == 'refined' else 'selected_refined_source_fallback'
        poses.append(np.asarray(camera, dtype=float))
        origins.append(dict(frame_id=frame, origin=origin, source_status=row['status'],
                            refined_status=status, online_pose=row['status'] in TRACKED))
    return poses, origins


def make_adapter(run, output, arm, count):
    run, output = Path(run), Path(output)
    source, selected = journals(run, count, arm)
    ids, offline = load_registered_tum(run/'traj/est_poses_full.txt', index_column=True)
    if ids.tolist() != list(range(count)):
        raise ValueError('own full source table must cover reader IDs in order')
    poses, origins = selected_cameras(source, selected, offline, arm)
    output.mkdir(parents=True, exist_ok=False)
    (output/'traj').mkdir()
    shutil.copyfile(run/'cfg.yaml', output/'cfg.yaml')
    table = np.column_stack([np.arange(count), np.asarray(poses)[:,:3,3],
                             Rotation.from_matrix(np.asarray(poses)[:,:3,:3]).as_quat()])
    np.savetxt(output/'traj/est_poses_full.txt', table, fmt=['%d']+['%.17g']*7)
    audit = output/'pose_origins.jsonl'
    audit.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in origins))
    names = ['cfg.yaml', 'traj/est_poses_full.txt', 'causal_trajectory.jsonl', 'causal_metadata.json']
    if selected is not None:
        names += ['refined_trajectory.jsonl', 'refined_metadata.json']
    manifest = dict(scope='selected_online_mixed', arm=arm, run=str(run.resolve()),
        description='Own immutable causal/selected refined tracked cameras; own offline fill only on untracked inputs. Mixed full render is not an online observation.',
        frame_count=count, ground_truth_used=False,
        inputs={name:{'path':str((run/name).resolve()), 'sha256':sha(run/name)} for name in names},
        source_tracked_frame_ids=[r['frame_id'] for r in source if r['status'] in TRACKED],
        refined_frame_ids=[] if selected is None else [r['frame_id'] for r in selected if r['status']=='refined'],
        fallback_frame_ids=[] if selected is None else [r['frame_id'] for r in selected if r['status']=='fallback'],
        nononline_filled_frame_ids=[r['frame_id'] for r in origins if not r['online_pose']],
        config_sha256=sha(output/'cfg.yaml'), trajectory_sha256=sha(output/'traj/est_poses_full.txt'),
        origins_sha256=sha(audit))
    write_json(output/'adapter_manifest.json', manifest)
    return manifest


def common_support(count, nodes, sources):
    if set(nodes) != set(ARMS) or set(sources) != set(ARMS):
        raise ValueError('common support requires exactly four arms')
    tracked = []
    for arm in ARMS:
        validate_source(sources[arm], count)
        tracked.append({r['frame_id'] for r in sources[arm] if r['status'] in TRACKED})
    common = sorted(set.intersection(*tracked))
    nt = common_nt(count, [nodes[a] for a in ARMS])
    return dict(common_nontraining_frame_ids=nt, common_tracked_frame_ids=common,
                common_online_nontraining_frame_ids=sorted(set(nt)&set(common)))


def aggregate(records, ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('aggregation support must be nonempty unique IDs')
    lookup = {r['frame_id']:r for r in records}
    if len(lookup) != len(records) or not set(ids) <= lookup.keys():
        raise ValueError('metric rows missing/duplicated')
    result = {}
    for key in METRICS:
        values = [lookup[i].get(key) for i in ids]
        if any(v is None or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
            raise ValueError(f'incomplete finite {key} support')
        result[key] = dict(mean=float(np.mean(values)), coverage=len(values))
    return result


def distribution(values):
    values = [float(v) for v in values if isinstance(v, (int,float)) and math.isfinite(v)]
    return dict(count=len(values), mean=float(np.mean(values)) if values else None,
                median=float(np.median(values)) if values else None,
                p95=float(np.percentile(values,95)) if values else None,
                maximum=max(values) if values else None, sum=sum(values))


def activation(source, selected):
    flows = [r['flow_initialization'] for r in source if 'flow_initialization' in r]
    diagnostics = [] if selected is None else [r['refinement'] for r in selected]
    out = dict(source_counts=dict(Counter(r['status'] for r in source)), flow_attempts=len(flows),
        flow_status=dict(Counter(r.get('status') for r in flows)),
        flow_seed_uses=dict(Counter(r.get('seed_used') for r in flows)),
        tracking_seconds=distribution([r.get('tracking_seconds') for r in source]),
        flow_seconds=distribution([r.get('seconds') for r in flows]),
        refined_counts={} if selected is None else dict(Counter(r['status'] for r in selected)),
        fallback_reasons=dict(Counter(r.get('fallback') for r in diagnostics if r.get('fallback'))),
        distributions={key:distribution([r.get(key) for r in diagnostics]) for key in
            ('queue_wait_seconds', 'seconds', 'solver_seconds', 'updates', 'rejected_updates',
             'render_calls', 'support_pixels', 'effective_support_pixels', 'max_translation_gradient',
             'max_rotation_gradient', 'static_map_gaussians', 'dynamic_map_gaussians', 'map_age_frames')})
    out['timing_note'] = 'Source tracking, flow, queue, handler(seconds), solver are separate recorded distributions; worker wall and sampled NVML are concurrent, not isolated latency.'
    return out


def report_scope(ids, poses, gt, timestamps):
    if len(ids) < 3:
        return dict(frame_ids=list(ids), unavailable_reason='fewer than three associated poses')
    return pose_report(ids, poses, gt, timestamps)


def trajectory(run, count, arm, common_ids, common_online_nt):
    from src import config
    from src.utils.datasets import get_dataset
    run = Path(run)
    cfg = config.load_config(str(run/'cfg.yaml'))
    cfg['save_gt_poses'] = False
    reader = get_dataset(cfg, device='cpu', rectify_depth=True)
    if len(reader) != count:
        raise ValueError('reader horizon mismatch')
    times = reader_timestamps(reader, cfg['data']['input_folder'])
    gt, gt_metadata = normalize_gt(reader.poses)
    source, selected = journals(run, count, arm)
    ids, full = load_registered_tum(run/'traj/est_poses_full.txt', index_column=True)
    source_lookup = {r['frame_id']:r['c2w'] for r in source if r['status'] in TRACKED}
    selected_lookup = source_lookup if selected is None else {r['frame_id']:r['c2w'] for r in selected if r['source_status'] in TRACKED}
    own = sorted(source_lookup)
    scopes = {'source_filled_offline':report_scope(ids, full, gt, times)}
    for name, support, lookup in [('causal_source_own',own,source_lookup),
            ('selected_online_own',own,selected_lookup),
            ('causal_source_common',common_ids,source_lookup),
            ('selected_online_common',common_ids,selected_lookup),
            ('causal_source_common_online_nt',common_online_nt,source_lookup),
            ('selected_online_common_online_nt',common_online_nt,selected_lookup)]:
        scopes[name] = report_scope(support, [lookup[i] for i in support], gt, times)
    checkpoint = load_checkpoint(run/'flow4d/flow4d_map.pt')
    return dict(ground_truth_convention=CONVENTION, gt_normalization=gt_metadata,
        protocol='GT only used in evaluation; scale1 SE3 primary; Sim3 diagnostic only; true 1s +/-0.03s pairs on declared support',
        scopes=scopes, mapper_nodes=node_trajectories(checkpoint,gt,times),
        activation=activation(source, selected), rgb_timestamps_seconds=times,
        pins={name:sha(run/name) for name in ['cfg.yaml','traj/est_poses_full.txt','causal_trajectory.jsonl'] +
              (['refined_trajectory.jsonl'] if selected is not None else [])})


def collect(root, compatibility=None):
    """Strict collection; callers must verify real stage exits and seals first."""
    from scripts.run_flow4d_hybrid_matrix import require_complete_matrix
    root = Path(root)
    require_complete_matrix(root,compatibility=compatibility)
    report, metric_rows, pose_rows = {}, [], []
    for scene, count in SCENES.items():
        paths = {a:root/'evaluation'/scene/a for a in ARMS}
        evidence = {a:read_json(paths[a]/'training/training_evidence.json') for a in ARMS}
        runs = {a:Path(evidence[a]['run']) for a in ARMS}
        sources = {a:journals(runs[a], count, a)[0] for a in ARMS}
        support = common_support(count, {a:evidence[a]['training_frame_ids'] for a in ARMS}, sources)
        if not support['common_nontraining_frame_ids']:
            raise ValueError('empty common nontraining support')
        scene_result = dict(ground_truth_convention=CONVENTION, **support, arms={})
        for arm in ARMS:
            result = {'training':evidence[arm]}
            for scope in RENDER_SCOPES:
                payload = read_json(paths[arm]/scope/'metrics.json')
                result[scope] = dict(all_frames=aggregate(payload['frames'],list(range(count))),
                    common_nontraining=aggregate(payload['frames'],support['common_nontraining_frame_ids']),
                    metric_masks=payload['metric_masks'], hashes=payload['hashes'])
                for selection in ('all_frames','common_nontraining'):
                    for metric, values in result[scope][selection].items():
                        metric_rows.append(dict(scene=scene,arm=arm,cameras=scope,support=selection,metric=metric,**values))
                online_nt = support['common_online_nontraining_frame_ids']
                if online_nt:
                    result[scope]['common_online_nontraining'] = aggregate(payload['frames'],online_nt)
            tr = trajectory(runs[arm], count, arm, support['common_tracked_frame_ids'], support['common_online_nontraining_frame_ids'])
            write_json(paths[arm]/'trajectory.json', tr)
            result['trajectory'] = tr
            for scope, values in tr['scopes'].items():
                if 'ate' in values:
                    pose_rows.append(dict(scene=scene,arm=arm,scope=scope,count=values['matched'],
                        ate_rmse_m=values['ate']['rmse_m'],rpe_1s_translation_rmse_m=values['rpe_fixed_time']['translation_rmse_m'],
                        rpe_1s_rotation_rmse_deg=values['rpe_fixed_time']['rotation_rmse_deg'],
                        rpe_1s_pairs=len(values['rpe_fixed_time']['pairs'])))
            scene_result['arms'][arm] = result
        report[scene] = scene_result
    write_json(root/'matrix_summary.json', report)
    for name, records in [('reconstruction_metrics.csv',metric_rows),('trajectory_metrics.csv',pose_rows)]:
        with (root/name).open('w',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    table = ['| Scene | Arm | Source common ATE (m) | Selected common ATE (m) | Own common NT observed PSNR | Mixed common NT observed PSNR |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for scene, data in report.items():
        for arm, result in data['arms'].items():
            scopes = result['trajectory']['scopes']
            source_ate = scopes['causal_source_common'].get('ate',{}).get('rmse_m')
            selected_ate = scopes['selected_online_common'].get('ate',{}).get('rmse_m')
            values = [source_ate, selected_ate,
                      result['own_source']['common_nontraining']['psnr_observed']['mean'],
                      result['selected_online_mixed']['common_nontraining']['psnr_observed']['mean']]
            cells = ['unavailable' if v is None else f'{v:.6f}' for v in values]
            table.append('| '+' | '.join([scene,arm,*cells])+' |')
    (root/'matrix_results_table.md').write_text('\n'.join(table)+'\n')
    plots(root, metric_rows, pose_rows)
    return report


def plot_data(reconstruction, poses):
    panels = []
    for scene in SCENES:
        series = {cameras:[next(r['mean'] for r in reconstruction if r['scene']==scene
            and r['arm']==a and r['cameras']==cameras and r['support']=='common_nontraining'
            and r['metric']=='psnr_observed') for a in ARMS] for cameras in RENDER_SCOPES}
        panels.append(dict(scene=scene,metric='psnr_observed',support='common_nontraining',series=series))
        panels.append(dict(scene=scene,metric='ate_rmse_m',support='common_tracked',
            series={'selected_online_common':[next((r['ate_rmse_m'] for r in poses if r['scene']==scene
                and r['arm']==a and r['scope']=='selected_online_common'),None) for a in ARMS]}))
    return dict(arms=list(ARMS),panels=panels)


def plots(root, reconstruction, poses):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15,8), constrained_layout=True)
    data = plot_data(reconstruction,poses)
    x = np.arange(4)
    for column, scene in enumerate(SCENES):
        ax = axes[0,column]
        for offset, cameras in [(-.18,'own_source'),(.18,'selected_online_mixed')]:
            values = data['panels'][column*2]['series'][cameras]
            ax.bar(x+offset, values, .36, label=cameras)
        ax.set(title=scene, ylabel='Common NT observed PSNR (dB)', xticks=x, xticklabels=ARMS)
        ax.tick_params(axis='x',rotation=25); ax.legend(fontsize=8)
        ax = axes[1,column]
        values = data['panels'][column*2+1]['series']['selected_online_common']
        ax.bar(x,np.asarray(values,dtype=float)); ax.set(ylabel='Common tracked selected SE3 ATE (m)',xticks=x,xticklabels=ARMS)
        ax.tick_params(axis='x',rotation=25)
    fig.savefig(root/'matrix_results.png',dpi=180)
    fig.savefig(root/'matrix_results.pdf')
    plt.close(fig)
    data['source_hashes'] = {name:sha(root/name) for name in
        ('matrix_summary.json','reconstruction_metrics.csv','trajectory_metrics.csv')}
    data['output_hashes'] = {name:sha(root/name) for name in ('matrix_results.png','matrix_results.pdf')}
    write_json(root/'plot_data.json',data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    adapter = sub.add_parser('adapter')
    adapter.add_argument('--run',type=Path,required=True)
    adapter.add_argument('--output',type=Path,required=True)
    adapter.add_argument('--arm',choices=ARMS,required=True)
    adapter.add_argument('--frames',type=int,required=True)
    collection = sub.add_parser('collect')
    collection.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'adapter':
        make_adapter(args.run,args.output,args.arm,args.frames)
    else:
        collect(args.root)


if __name__ == '__main__':
    main()
