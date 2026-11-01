"""Numerical SO(3) normalization of evaluation-only Bonn reader GT."""
import hashlib
import numpy as np
from .trajectory import validate_poses

CONVENTION='Bonn reader native corrected GT, normalized to first associated GT pose, plus uniform numerical SO(3) SVD projection; not shared raw GT'


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


def normalize_gt(values):
    """SVD-project modestly non-orthogonal GT rotations; reject invalid inputs."""
    raw=np.asarray(values,dtype=np.float64)
    if raw.ndim!=3 or raw.shape[1:]!=(4,4) or len(raw)==0 or not np.isfinite(raw).all():
        raise ValueError('GT must be finite nonempty Nx4x4 matrices')
    if not np.allclose(raw[:,3,:],[0,0,0,1],rtol=0,atol=1e-8):raise ValueError('invalid homogeneous GT row')
    rotations=raw[:,:3,:3]; determinants=np.linalg.det(rotations)
    if np.any(determinants<=0):raise ValueError('GT rotation reflection or singularity')
    errors=np.max(np.abs(rotations.transpose(0,2,1)@rotations-np.eye(3)),axis=(1,2))
    if np.any(errors>1e-3):raise ValueError('GT rotation orthogonality exceeds 1e-3')
    u,_,vt=np.linalg.svd(rotations); normalized=u@vt
    if np.any(np.linalg.det(normalized)<=0):raise ValueError('SVD produced reflected GT rotation')
    output=raw.copy();output[:,:3,:3]=normalized
    if not np.array_equal(output[:,:3,3],raw[:,:3,3]):raise AssertionError('GT translation changed')
    validate_poses(output)
    return output,{'schema':'localization-gt-so3-v2','frame_count':len(raw),
        'method':'SVD U @ Vt; uniformly applied to every reader GT rotation',
        'max_allowed_orthogonality_error':1e-3,'max_orthogonality_error_before':float(errors.max()),
        'max_abs_rotation_change':float(np.max(np.abs(normalized-rotations))),
        'translation_exactly_unchanged':True,'raw_sha256':array_hash(raw),'normalized_sha256':array_hash(output),
        'hash_encoding':'C-contiguous little-endian float64 4x4 matrices', 'ground_truth_convention':CONVENTION}


def stamp_convention(value):
    if isinstance(value,dict):
        for key,val in value.items():
            if key=='ground_truth_convention': value[key]=CONVENTION
            else: stamp_convention(val)
    elif isinstance(value,list):
        for val in value:stamp_convention(val)
