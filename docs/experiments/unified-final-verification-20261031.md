# Unified runtime verification — 2026-10-31

Validated execution commit: `08624bb9c9b8b4d7de90b1bd412f000f9ae7a8b1`,
branch `work/suite-baseline-20261030`, dedicated `flow-droid` environment.
The complete358-frame four-arm quality experiment remains pinned to
`3f8799f`; it is not relabeled with this later compatibility commit.

## CPU and workspace entry

281 CPU tests pass, with39 native-CUDA tests explicitly skipped:
`/tmp/flow-droid-unified-final-cpu-20261031.log`.
The workspace's actual `scripts/activate.sh` also exits0, selects this unified
worktree, verifies faithful FourierK4 and automatic final4500 configuration,
and runs the same281-test suite with CUDA hidden. Its log is
`/tmp/flow-droid-workspace-final-activation-20261031.log`. Explicitly empty
`CUDA_VISIBLE_DEVICES` is preserved; the unset default is authorized GPU2.

## Native allocator boundary

`review_artifacts/walking_oom_audit_20261031/native_cache_final/report.json`
passes using the actual mapper helper and a trainable loaded completed
Fourier0 map. A deleted256MiB scratch allocation increased reserved memory
from56623104 to325058560 bytes. The helper reduced reserved memory back to
56623104 bytes; live allocation stayed56440832 bytes. Model/camera/optimizer
membership, all3779 recorded tensors,601 parameters and CPU/CUDA RNG hashes
were unchanged. No gradients were populated in this loaded native fixture;
the CPU contracts additionally exercise nonempty gradients and Adam updates.
Original map, final manifest and source hashes were unchanged. This proves
release of unused allocator blocks, not bounded long-sequence memory, final
quality equivalence or bitwise whole-SLAM reproduction.

## Actual supervised native runtime

Command, from this worktree:

```bash
python -B scripts/run_temporal_pose_matrix.py \
  --output-root Outputs/unified_final_smoke_20261031 --smoke-only --run
```

Final controller `state.json` is `complete`, `native_smoke_verified: true`;
all three jobs return0 and their owned process groups have drained. Both
160-frame runs complete online mapping, automatic20-step final refinement,
checkpoint/evaluation persistence and full trajectory filling. Every saved
source commit equals the validated runtime above. The official runner itself
verified finite temporal tensors, the faithful profile and source-camera
immutability. GPU3 lacked18GB free for training, so both training jobs used
GPU2, with overlap only after successful `Tracking Done!` and sufficient free
memory. The native gradient job used GPU3. No external process was stopped.

| Job | Physical GPU | Observed seconds | Sampled own-PGID NVML peak MiB |
| --- | ---: | ---: | ---: |
| smoke_gmm | 2 | 369 (rounded) | 8826 |
| smoke_fourier_pose | 2 | 420 (rounded) | 8830 |
| smoke_fourier_native_gradient | 3 | 10 (rounded) | 472 |

These shared-resource observations are not an efficiency comparison. GMM has
86 disabled camera-fit events and no camera updates. Fourier has86 events,
32 accepted optimized cameras and1275 total attempted updates. Its pure RGB-D
gradient gate passes on2179 dynamic Gaussians: opacity and rotation bias/cosine/
sine gradients are finite and nonzero without temporal regularization or an
optimizer step. The full4500-step new-commit long-sequence matrix has not been
rerun; full quality evidence remains the completed3f8799f experiment.

## Native evo fix consumed by the real SLAM path

`review_artifacts/native_evo_smoke_08624bb_20261031/completed_check_v3/report.json`
independently reconstructs the same run's160 registered reader GT poses and18
keyframes on CPU, with CUDA uninitialized. Exact `video.npz` Sim(3) KF RMSE
is.0034706132267136335m, differing from the new native log by1.73e-18m; scale
is.9309906281262473. All seven current native KF statistics match independently.
Full Sim(3) RMSE is.004601536971317999m in the log and.004601512972945634m
from the six-decimal TUM export, a2.40e-8m difference consistent with pose
export rounding. Unaligned RMSE is.007998740486002081m, so the real caller
now consumes the aligned trajectory. Independent formal SE(3)/scale1 full
RMSE is.004765643072006144m. These protocols remain separate; no old log is
overwritten and no correction is presented as an accuracy improvement.

## Paper assets and unresolved findings

The full four-arm analysis and96 unmodified native render passes are complete.
`review_artifacts/temporal_pose_20261031_r2/publication_final_r2/` contains the
final7.2-inch PDF/SVG and800dpi figures. The revision only separates overlapping
cost-plot titles; all metric values/TSV and the other seven PNGs match the first
package exactly, which remains preserved.

`architecture/final/` documents the new Fourier runtime with optional,
default-off prebirth. `architecture/paper_gmm/` separately documents the
historical GMM manuscript and fixed-camera external checkpoint refinement.
Both use real input thumbnails and explicitly schematic geometry. The main
paper is still an8-page historical GMM study; the new pilot is a separate
3-page supplement. It reports regressions and the unchanged dynamic artifact.

Prebirth fitting is implemented and mechanically verified, but regresses the
completed Sync2 pilot and stays disabled. FourierK4 is the requested faithful
port, not an established overall quality improvement. Right-edge dynamic
artifacts, extreme final-refinement axis growth, observation support lifecycle,
motion validity and reappearance association remain unresolved. Screen-radius
pruning alone and unknown/offscreen deletion do not establish a repair.
