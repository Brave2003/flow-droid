"""Per-input, measured-RGBD flow seeds owned by the causal tracker."""
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _se3(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-6, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-4, rtol=0)):
        return None
    return matrix.copy()


def pose7_from_w2c(w2c, *, device, dtype):
    """Convert a metric W2C matrix to DROID's translation/xyzw representation."""
    matrix = _se3(w2c)
    if matrix is None:
        raise ValueError('flow initial pose must be a finite SE(3) W2C matrix')
    pose = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]
    return torch.as_tensor(pose, device=device, dtype=dtype)


class FlowInitializer:
    """Keep the preceding input, then observe its final tracked W2C after BA.

    Evidence is cached by ordered input IDs in GeometryFrontend; poses are
    composed afresh. This object never belongs to shared video/map snapshots.
    Warmup observations advance input ownership without inventing a pose.
    """
    def __init__(self, geometry):
        self.geometry = geometry
        self.previous = None
        self.pending = None

    def propose(self, frame_id, image, measured_depth, intrinsics_full):
        started = time.perf_counter()
        frame_id = int(frame_id)
        image = image.detach().cpu().clone()
        depth = None if measured_depth is None else torch.as_tensor(measured_depth).detach().cpu().clone()
        previous = self.previous
        report = {'method': 'flow_init', 'frame_id': frame_id,
                  'reference_frame_id': None if previous is None else previous['frame_id'],
                  'reference_policy': 'previous_input_final_tracked',
                  'source_pose_provenance': None if previous is None else previous['pose_source'],
                  'evidence': 'measured_rgbd_bidirectional_raft_rigid',
                  'status': 'fallback', 'reason': 'no_previous_input',
                  'fit': None, 'static_coverage': 0.,
                  'raw_translation_m': None, 'raw_rotation_deg': None,
                  'applied_translation_m': None, 'applied_rotation_deg': None,
                  'candidate_seed': None, 'scratch_seed': None, 'seed_used': 'legacy'}
        self.pending = {'frame_id': frame_id, 'image': image, 'depth': depth, 'report': report}
        geometry = self.geometry
        hits, misses, raft = geometry.cache_hits, geometry.cache_misses, geometry.raft_forward_count
        geometry.events.append(report)
        try:
            if previous is None:
                return None, report
            if previous['w2c'] is None:
                report['reason'] = 'previous_input_untracked'
                return None, report
            evidence = geometry.pair_evidence(previous['image'], image,
                previous['depth'], depth, intrinsics_full,
                key=(previous['frame_id'], frame_id))
            report['fit'] = dict(evidence['summary'])
            if evidence['transform'] is None:
                report['reason'] = evidence['summary']['status']
                return None, report
            relative = _se3(evidence['transform'])
            if relative is None:
                report['reason'] = 'invalid_relative_se3'
                return None, report

            reliability = torch.as_tensor(evidence['static_reliability'])
            reliable = (torch.isfinite(reliability) & (reliability > .5)
                        & evidence['support'] & ~evidence['conflict'])
            coverage = float(reliable.float().mean()) if reliable.numel() else 0.
            coverage = float(np.clip(coverage, 0., 1.))
            translation = relative[:3, 3]
            rotation = Rotation.from_matrix(relative[:3, :3]).as_rotvec()
            with np.errstate(over='ignore'):
                raw_t = float(np.linalg.norm(translation))
            raw_r = float(np.linalg.norm(rotation))
            if not np.isfinite([raw_t, raw_r]).all():
                report['reason'] = 'nonfinite_motion_norm'
                return None, report
            report.update(static_coverage=coverage, raw_translation_m=raw_t,
                          raw_rotation_deg=float(np.degrees(raw_r)))
            if coverage <= 0:
                report['reason'] = 'no_reliable_static_coverage'
                return None, report

            # Factors <= 1 preserve small/zero motion.
            t_scale = min(1., .01 * coverage / raw_t) if raw_t > 0 else 1.
            r_scale = min(1., np.radians(.1) * coverage / raw_r) if raw_r > 0 else 1.
            bounded = np.eye(4)
            bounded[:3, 3] = translation * t_scale
            bounded[:3, :3] = Rotation.from_rotvec(rotation * r_scale).as_matrix()
            report.update(status='accepted', reason='reliable_rigid_motion',
                          applied_translation_m=float(raw_t * t_scale),
                          applied_rotation_deg=float(np.degrees(raw_r * r_scale)))
            return bounded @ previous['w2c'], report
        except BaseException as error:
            report.update(status='failed', reason='initialization_exception', error=str(error))
            raise
        finally:
            report.update(seconds=time.perf_counter()-started,
                cache_hit_delta=geometry.cache_hits-hits, cache_miss_delta=geometry.cache_misses-misses,
                raft_forward_delta=geometry.raft_forward_count-raft,
                cache_hits=geometry.cache_hits, cache_misses=geometry.cache_misses,
                raft_forward_count=geometry.raft_forward_count)

    def observe(self, frame_id, final_w2c, pose_source):
        """Advance on every input, including warmup and rejected candidates."""
        if self.pending is None or self.pending['frame_id'] != int(frame_id):
            raise ValueError('observe must match the current flow initialization input')
        final = None if final_w2c is None else _se3(final_w2c)
        if final_w2c is not None and final is None:
            raise ValueError('final tracked pose must be a finite SE(3) W2C matrix')
        self.pending['report']['final_pose_source'] = pose_source
        self.previous = {key: self.pending[key] for key in ('frame_id', 'image', 'depth')}
        self.previous.update(w2c=final, pose_source=pose_source)
        self.pending = None
