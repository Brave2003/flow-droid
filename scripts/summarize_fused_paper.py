"""Check native-reader evaluation manifests and aggregate retained/excluded error."""
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path('Outputs/fused_reliability_20261029/paper_protocol')
    old = Path('Outputs/fourier_full439_20261028')
    native = Path('Outputs/paper_metric_validation_20261028/native_post')
    directories = {'native-post': native, 'gmm-pre': old/'gmm_pre_paper',
                   'gmm-post': old/'gmm_post_paper', 'fourier-pre': old/'fourier_pre_paper',
                   'fourier-post': old/'fourier_post_paper'}
    for arm in ('base', 'u', 'scheduler', 'both'):
        for stage in ('pre', 'post'):
            directories[arm+'-'+stage] = root/(arm+'-'+stage)
    counts = None
    reference_config = sha(Path('Outputs/metric3d_full439_20261028/native/effective_config.yaml'))
    reference_input = sha(Path('Outputs/metric3d_full439_20261028/native/before_opt/input_paths.json'))
    result = {}
    collected = {}
    union = set()
    total_channels = 3*640*480
    for label, directory in directories.items():
        data = json.loads((directory/'metrics.json').read_text())
        manifest = json.loads((directory/'manifest.json').read_text())
        rows = data['frames']
        collected[label] = rows
        union.update(map(int, data['training_frame_ids']))
        if len(rows) != 439 or sorted(r['frame_id'] for r in rows) != list(range(439)):
            raise ValueError(f'{label}: expected unique 439 frames')
        if (manifest['native_config']['sha256'] != reference_config or
                manifest['native_input_paths']['sha256'] != reference_input):
            raise ValueError(f'{label}: native config or input manifest differs')
        for key in ('checkpoint', 'projected_camera', 'native_config', 'native_input_paths'):
            if sha(manifest[key]['path']) != manifest[key]['sha256']:
                raise ValueError(f'{label}: changed {key}')
        current = [r['paper_valid_rgb_channels'] for r in rows]
        if counts is None:
            counts = current
        elif current != counts:
            raise ValueError(f'{label}: per-frame RGB-D mask differs')
        record = {'all439': data['groups']['all_frames']['mean'],
                  'reference438': data['groups']['reference_code_438_style']['mean'],
                  'common': data['groups']['common_heldout_native640_raw_depth']['mean'],
                  'common_count': data['groups']['common_heldout_native640_raw_depth']['frames']}
        if label.endswith('post'):
            full_sse = sum(10**(-r['observed_psnr_full']/10)*total_channels for r in rows)
            retained_sse = sum(10**(-r['paper_psnr']/10)*r['paper_valid_rgb_channels'] for r in rows)
            retained_channels = sum(current)
            excluded_channels = 439*total_channels-retained_channels
            record['pooled_error_partition'] = {
                'excluded_channel_fraction': excluded_channels/(439*total_channels),
                'excluded_sse_fraction': (full_sse-retained_sse)/full_sse,
                'excluded_mse': (full_sse-retained_sse)/excluded_channels,
                'retained_mse': retained_sse/retained_channels}
        result[label] = record
    common = sorted(set(range(439)) - union)
    if not common:
        raise ValueError('no common frames across historical and fresh maps')
    for label, rows in collected.items():
        lookup = {row['frame_id']: row for row in rows}
        result[label]['common_all_maps_full_psnr'] = sum(
            lookup[frame]['observed_psnr_full'] for frame in common) / len(common)
    result['_common_all_maps'] = {'count': len(common), 'frame_ids': common}
    (root/'comparison-v2.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
