"""Prepare exact own-trajectory cameras for native-reader evaluation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.flow_droid.evaluation.run_report import load_registered_tum
from src.flow_droid.evaluation.trajectory import validate_poses


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path('Outputs/fused_reliability_20261029').resolve()
    output = root / 'paper_protocol'
    output.mkdir(exist_ok=True)
    common = json.loads((root / 'summary.json').read_text())['common_frame_ids']
    (output / 'common269.json').write_text(json.dumps(common, indent=2))
    for arm in ('base', 'u', 'scheduler', 'both'):
        source = root / arm / 'bonn_balloon/traj/est_poses_full.txt'
        ids, poses = load_registered_tum(source, index_column=True)
        if len(ids) != 439 or set(ids) != set(range(439)):
            raise ValueError(f'invalid 439-frame trajectory: {source}')
        validate_poses(poses)
        rotations = poses[:, :3, :3]
        orth = float(np.max(np.abs(rotations.transpose(0, 2, 1) @ rotations - np.eye(3))))
        det_error = float(np.max(np.abs(np.linalg.det(rotations) - 1)))
        derived = output / f'{arm}-cameras.npz'
        if derived.exists():
            raise FileExistsError(derived)
        np.savez_compressed(derived, frame_ids=ids, c2w=poses)
        with np.load(derived) as saved:
            unchanged = poses[:, :3, 3].tobytes() == saved['c2w'][:, :3, 3].tobytes()
            exact = poses.tobytes() == saved['c2w'].tobytes()
        if not unchanged or not exact:
            raise ValueError('derived cameras differ from source conversion')
        metadata = {'protocol': 'own TUM quaternion converted to SE3; no projection, GT fitting or scale fitting',
                    'source_path': str(source), 'source_sha256': sha(source),
                    'derived_path': str(derived), 'derived_sha256': sha(derived),
                    'frames': len(ids), 'translation_bytes_identical': unchanged,
                    'all_matrix_bytes_identical': exact, 'max_orthogonality_error': orth,
                    'max_determinant_error': det_error,
                    'script_sha256': sha(Path(__file__).resolve())}
        (output / f'{arm}-cameras.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
