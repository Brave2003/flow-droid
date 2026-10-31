"""Aggregate eight full-sequence reports using the union of four training sets."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate_full_sequence import common_nontraining


def summarize(paths):
    reports = [json.loads(Path(path).read_text()) for path in paths]
    if len(reports) != 8:
        raise ValueError('expected four arms with pre and post reports')
    frame_count = reports[0].get('frame_count', len(reports[0]['frames']))
    for report in reports:
        ids = [row['frame_id'] for row in report['frames']]
        if len(ids) != frame_count or set(ids) != set(range(frame_count)):
            raise ValueError('each report must have complete unique input frame IDs')
    for index in range(0, 8, 2):
        if set(reports[index]['training_frame_ids']) != set(reports[index + 1]['training_frame_ids']):
            raise ValueError('pre and post node sets differ')
    common = common_nontraining(frame_count, [report['training_frame_ids'] for report in reports[::2]])
    if not common:
        raise ValueError('no common nontraining frames')
    results = []
    all_means = []
    segments = []
    for report in reports:
        rows = {row['frame_id']: row for row in report['frames']}
        mean_all = report['mean_all'] if 'mean_all' in report else report['mean_all439']
        keys = mean_all.keys()
        results.append({key: sum(rows[i][key] for i in common)/len(common) for key in keys})
        all_means.append(mean_all)
        boundaries = [round(frame_count * index / 4) for index in range(5)]
        segments.append([{key: sum(rows[i][key] for i in range(start, end))/(end-start)
                          for key in keys} for start, end in zip(boundaries, boundaries[1:])])
    interaction = {}
    for phase, offset in (('pre', 0), ('post', 1)):
        interaction[phase] = {}
        for label, means in (('all439', all_means), ('common_nontraining', results)):
            interaction[phase][label] = {
                key: means[6+offset][key] - means[2+offset][key]
                     - means[4+offset][key] + means[offset][key]
                for key in ('psnr_observed', 'depth_l1_expected')}
    union = sorted(set(range(frame_count)) - set(common))
    node_hash = hashlib.sha256(json.dumps(union, separators=(',', ':')).encode()).hexdigest()
    return {'training_union': union, 'training_union_sha256': node_hash,
            'common_frame_ids': common, 'common_count': len(common),
            'report_order': ['base_pre', 'base_post', 'u_pre', 'u_post',
                             'scheduler_pre', 'scheduler_post', 'both_pre', 'both_post'],
            'all_means': all_means, 'common_means': results, 'segments': segments,
            'primary_psnr_metric': 'psnr_observed: RGB-positive and valid-depth channels',
            'interaction': interaction}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reports', nargs=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.reports), indent=2, allow_nan=False))
