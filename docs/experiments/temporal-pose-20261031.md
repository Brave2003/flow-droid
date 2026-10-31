# Sync2 Fourier and prebirth-pose experiment — 2026-10-31

## Provenance and historical Fig1

The historical Fig1 right-side ghost was rendered from
`Outputs/suite_appearance_direct_gpu1_next_synchronous2/bonn_synchronous2/refine_4500_iso0/flow4d/flow4d_map.pt`
(SHA256 `711cef278b63ea2348cf2a20764a2e0c4a17951fbae53bf91ecb5c2fbd57fcf8`).
It used the Oct30 GMM runtime recovered in `7f7572f`, parent `9a5040f`, and
`pose_window=0`. It was not a newly executed `07a46fb` map. The later baseline
integration kept those map formulas while moving final_refine into the normal
online termination path. Original main-checkout Fig1 diagnostic reports and
artifacts are immutable historical evidence.

The ghost is reproducible at the fixed novel camera, comes from the dynamic
branch, and is not fixed by layout/resolution changes. Old dynamic points may
retain opacity after losing support, with extreme scale growth also present.
Unknown/offscreen observations do not establish disappearance. This change
does not implement per-Gaussian support lifecycle, reappearance association or
retirement, so it does not establish a complete ghost fix.

## Unified implementation

Worktree: `/home/zhaoyong/code/Flow-Droid/DROID-W/C:workspacefilestmpflow-droid-fused-reliability-20261029`.
Branch `work/suite-baseline-20261030`; original snapshot `7f7572f`, automatic
same-backend final_refine integration `07a46fb`. The new experiment seals one
subsequent runtime commit before starting; its exact ID/hashes are recorded in
`experiment.json` and every checkpoint/manifest.

- Fourier port source: local `efficient-4DGS-SLAM@70940c1dffe721ffdf11cd04d7b6f02823bd3986`.
  Opacity Fourier plus right-composed normalized SO(3) rotation; K4, bias2;
  source bias LR .01, coefficients .001, fixed birth group LR .04; .001
  frequency-squared and adjacent-node effective-opacity regularizers. GMM
  tensors are absent from Fourier checkpoints. CPU source value/gradient
  agreement was checked directly; native image gradients are a separate gate.
- Prebirth pose fits the new camera to the existing static map BEFORE node
  registration/insertion. Map/offset parameters and map Adam are frozen.
  DROID source S stays separate from active A; later source revision uses
  `C=A_old inv(S_old); A_new=C S_new`. No frontend feedback or relative-motion
  prior is added. Existing joint window remains zero in every arm.
- Fixed prospective settings: 15 updates; opacity >=.9; measured depth >.01m;
  static depth agreement .05+.02z; >=256 initial support pixels; RGB/depth
  SmoothL1 scales .05 with .95/.05 weights; camera LRs .003/.001; per-step
  bounds .005m/.005rad; source-relative bounds .05m/3deg. Expected static depth
  uses a detached opacity denominator in the objective. Support is fixed from
  the initial render, with continued support checks. These settings were not
  tuned against ground truth. `prebirth_pose.jsonl` records fallbacks and work.
- Screen pruning now keeps old radii, gives exact clones inherited radii and
  newly positioned split children zero unknown history, then clears history
  after pruning. This fixes the rule's mechanics; final_refine does not add
  pruning. All four fresh arms share the correction.

## Prospective comparison

Input `bonn_synchronous2`, 358 frames, seed43, measured RGB-D, original DROID-W
uncertainty/affine/DINO/local BA. Loop/global/final BA and map feedback off.
All arms: online1050/50, observation stride2, online iso1, automatic
final_refine4500/iso0, all saved nodes, at most10 random views/step.

| Arm | Time model | Prebirth pose | GPU preference |
| --- | --- | ---: | ---: |
| gmm_pose0 | GMM | 0 | 2 |
| gmm_pose15 | GMM | 15 | 2 |
| fourier_pose0 | faithful K4 | 0 | 3 |
| fourier_pose15 | faithful K4 | 15 | 3 |

GPU2 and GPU3 are authorized for at most two experiment jobs each. External
users' processes are untouched; insufficient memory queues the next job.
There are two 160-frame smokes (final20), followed by native Fourier-gradient
verification, before any full run. A failed smoke blocks full execution.
Controller owns only its process groups and retains failure evidence.

Full-frame evaluations use each arm's source cameras, then the same GMM0 source
cameras for the other arms. Source trajectory and map-node active trajectory
must be reported separately; no claim that mapper-only correction improves the
source trajectory. Frame subsets, actual node lists, source trajectory hashes
and DROID revisions can differ with asynchronous scheduling and must be checked.
Common nontraining means complement of the UNION of all four node sets.
Novel-view Fig1 panels have no RGB ground truth and are qualitative evidence.

## Validation before CUDA

Full dedicated-environment CPU suite: 249 tests, OK, skipped39 (native CUDA).
Log `/tmp/flow-droid-unified-temporal-pose-cpu-20261031.log`. Six fully resolved
experiment configs pass CPU preflight. GMM controls explicitly override the
inherited faithful profile to legacy; the temporal model itself remains GMM.
Cross-review checked pose fusion/freezing, Fourier topology/checkpoint/Adam,
screen-radius lifecycle and runner isolation/failure behavior.

CUDA results pending. The controller will retain source/config pins, commands,
return codes, wall time and sampled NVML process-group peak memory under
`Outputs/temporal_pose_matrix_20261031/`. Sampled NVML is distinguished from
any per-process PyTorch allocation statistic. This document will be appended
with actual results; no improvement claim is made before measurement.

## First smoke attempt: insufficient warmup prefix

`4831c43`, output `Outputs/temporal_pose_matrix_20261031`, both64-frame
smokes failed before any map node was inserted. Historical Sync2 first12
keyframes are [0,9,18,27,36,45,54,63,72,81,90,99], and the first delayed
map event became available at frame144. Thus64 frames never initialized
the original frontend; this was a smoke selection error, not a Fourier or
pose-optimizer result. Both process groups were cleaned and the full matrix
was blocked. Logs/checkpoints/failed state are retained without overwriting.

The second attempt uses160 frames, keeping all frontend settings intact.
All full arms still use358 frames and the same original comparison budgets.
Fresh output: `Outputs/temporal_pose_matrix_20261031_r2`.
