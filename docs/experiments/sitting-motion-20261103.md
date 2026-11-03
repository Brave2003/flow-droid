# Sitting temporal motion support (2026-11-03)

This opt-in experiment uses measured RGB-D depth, current mapper W2C poses,
and the existing cached bidirectional RAFT flow. `nonrigid_evidence` and
`temporal_motion_support` must both be true. Reliable nonrigid residuals
create support; support propagates from a previous camera through a reliable
current-to-previous correspondence. Unknown or invalid flow/depth cannot
create or propagate support. Unknown flow falls back to finite U; non-finite U with no independently
supported motion remains unknown. The policy carries validity through birth,
flow and alpha/motion supervision while keeping full RGB-D observations.
Supported motion survives U revisions. Pose or cache changes
rebuild evidence and dependent support in frame order at the current available
frame. Evidence versions prevent reuse of stale ancestor support. This is a
mapper-only experiment; no ground-truth pose or segmentation is used.

Masks affect future training and point births. Updating a mask does not
reclassify existing Gaussians, so birth effects require a complete fresh run.
No points are deleted by this policy; the three configurations retain the
accepted GMM and disable screen-radius pruning. Evaluation-only checkpoints
persist camera evidence and cannot toggle the policy. They do not support SLAM
resume, and the flow cache is not checkpointed.

Candidate configs are derived from the three `suite_full/resolved` files with
only the two switches above enabled. Run sequentially on physical GPU 2 after
review and a native smoke; do not run this concurrently with another training
process on that GPU:

```bash
CUDA_VISIBLE_DEVICES=2 /home/zhaoyong/miniconda3/envs/flow-droid/bin/python run.py --config configs/flow_droid/sitting_motion_20261103/freiburg3_sitting_static.yaml --seed 43 --output /mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/optimization_sync_sitting_20261103/sitting_motion/static
CUDA_VISIBLE_DEVICES=2 /home/zhaoyong/miniconda3/envs/flow-droid/bin/python run.py --config configs/flow_droid/sitting_motion_20261103/freiburg3_sitting_rpy.yaml --seed 43 --output /mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/optimization_sync_sitting_20261103/sitting_motion/rpy
CUDA_VISIBLE_DEVICES=2 /home/zhaoyong/miniconda3/envs/flow-droid/bin/python run.py --config configs/flow_droid/sitting_motion_20261103/freiburg3_sitting_xyz.yaml --seed 43 --output /mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/optimization_sync_sitting_20261103/sitting_motion/xyz
```

The dedicated environment's native imports at implementation time resolve to
these files (SHA-256):

- `/home/zhaoyong/code/Flow-Droid/DROID-W/droid_backends.cpython-310-x86_64-linux-gnu.so`: `3bcc96e63c1fea987f60e9f75ab95b2fed20ec61e237df617d706465c50e4aee`
- `/home/zhaoyong/code/Flow-Droid/DROID-W/thirdparty/lietorch/lietorch_backends.cpython-310-x86_64-linux-gnu.so`: `f68815e0cba6d866e290c2590bb02a012cec5b888ed7adfdb4c82941e3e857b1`
- `/home/zhaoyong/code/Flow-Droid/DROID-W/thirdparty/diff-gaussian-rasterization-w-pose/diff_gaussian_rasterization/_C.cpython-310-x86_64-linux-gnu.so`: `a77f892a6ddd96884d48aec092c9e58da8b6b8e10be9dc116ff9a25aad7ddcbb`
- `/home/zhaoyong/code/Flow-Droid/DROID-W/thirdparty/simple-knn/simple_knn/_C.cpython-310-x86_64-linux-gnu.so`: `473eff38687a58ff02b730a2bf15ff34c70813df8f77ef323d73c2cc56e2bd64`
- `pretrained/raft-things.pth`: `fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1`
- `pretrained/droid.pth`: `46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526`

Native paths are environment-installed artifacts in the parent repository,
not compiled in this worktree. Recheck hashes immediately before any run.

## Review fix and CPU verification

The policy rejects `geometric_pose_window > 0` because mapper-side pose
changes otherwise invalidate predecessor evidence before insertion. The
policy is default-off; delayed U warping preserves unknown out-of-bounds and
non-finite samples only when enabled. A reliable dynamic residual can label a
pixel even when U is unknown; missing or invalid flow cannot. No flow cache or
frontend uncertainty is modified.

Verification with the dedicated interpreter and CUDA hidden:

```bash
CUDA_VISIBLE_DEVICES='' /home/zhaoyong/miniconda3/envs/flow-droid/bin/python -m unittest tests.test_temporal_motion_unknown tests.test_nonrigid_evidence tests.test_delayed_observations tests.test_u2d_workflow tests.test_flow4d_reference -v
CUDA_VISIBLE_DEVICES='' /home/zhaoyong/miniconda3/envs/flow-droid/bin/python -m unittest discover -s tests -v
```

The focused command passed 55 tests with 16 CUDA skips; the full suite passed
518 tests with 39 skips. An earlier full
CPU run failed three causal-map tests because test-constructed backends lacked
the new option field; the default-off fallback was corrected before the final
run. GPU-dependent tests are skipped in the CPU runs; no native GPU gate or
training was launched for this revision.

## Review fix: invalid dense flow

When temporal motion support is enabled, both components of a dense-flow
observation must be finite. Invalid observations are zeroed before loss
arithmetic and excluded from the L1 and spatial-gradient masks. This applies
to both directions in online and final-refinement dense flow paths. The
original flow tensor is retained for other consumers; the disabled policy
returns the original flow and mask unchanged.

```bash
CUDA_VISIBLE_DEVICES='' /home/zhaoyong/miniconda3/envs/flow-droid/bin/python -m unittest tests.test_temporal_motion_unknown tests.test_nonrigid_evidence tests.test_u2d_workflow -v
```

Result: 32 tests passed, 4 CUDA tests skipped. The CPU regression exercises
NaN and Inf, an unknown-U pixel, finite loss and gradients, and preservation
of supported finite values. No GPU execution was performed.
