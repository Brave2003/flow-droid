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

## Completed four-arm result at 3f8799f

All four358-frame runs completed automatic4500-step refinement. Seven native
full-frame evaluations completed (four own-source, three additional common
GMM0-source evaluations). All four saved-node lists contain the identical196
input IDs; common nontraining support is the remaining162 frames. Every arm
performed10800 online updates and4500 final updates with45000 sampled final
views. Actual temporal capacities differ: Fourier has36 trainable temporal
scalars per dynamic Gaussian versus25 for GMM, and pose15 has extra camera
work. This is one execution per arm, one sequence, one seed, not equal work.

Formal independently recomputed per-frame macro means using the same GMM0
source cameras for every arm:

| Arm | Full-image PSNR all358 dB ↑ | Full-image PSNR common162 dB ↑ | SSIM ↑ | LPIPS ↓ | Accumulated-depth L1 mm ↓ | Expected-depth L1 mm ↓ | Active196-node ATE mm ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GMM pose0 | 28.4120 | 28.1305 | .936756 | .115119 | 40.0049 | 50.4788 | 5.566252 |
| GMM pose15 | 26.8381 | 26.7316 | .922842 | .137706 | 46.0653 | 61.3749 | 6.749211 |
| Fourier pose0 | 27.9620 | 27.7452 | .937243 | .117857 | 39.4337 | 51.6627 | 5.566149 |
| Fourier pose15 | 27.5782 | 27.3531 | .931419 | .120289 | 38.0208 | 63.7507 | 6.650149 |

SSIM, LPIPS and depth columns use all358 frames. Depth uses valid measured
pixels. Expected depth means accumulated depth divided by alpha; do not
interchange these quantities. Active-node ATE uses each arm's saved active
cameras, registered ground truth and independently fitted SE(3), scale1. The
full source trajectories are offline-filled, with SE(3) ATE5.264532,
5.265358,5.264130,5.264688mm respectively. They are not causal online ATE.
Original DROID poses are not corrected by the map-only fitter. These are not
directly comparable to a Flow4D paper table with a different protocol.

Prebirth15 optimized136/195 eligible GMM cameras and106/195 Fourier cameras;
the other eligible nodes retained their original camera, and the first node
was anchored. Total recorded prebirth work was39.0718s and29.2543s. Despite
supported local objective reductions, final PSNR and active-node pose accuracy
regressed for both models. Prebirth stays off by default. Fourier0's valid
depth-mask PSNR33.0045dB is close to GMM0's33.009dB, while full-image PSNR is
lower; the full-image comparison must not be hidden by reporting only the
depth-valid mask. The training RGB loss uses its RGB brightness mask, not a
depth-valid mask. Fourier15's lower accumulated-depth error does not establish
better geometry when expected depth, RGB quality and pose accuracy worsen.
No confidence intervals, significance or overall method gain are inferred.

## Resource failure, adoption and measured work

The original9.5GB admission threshold launched Fourier15 while insufficient
memory remained on GPU3; that attempt OOMed. Root stopped the scheduler before
its fail-fast cleanup killed the three valid jobs, cleaned only the failed
Fourier15 process group3918851, and preserved all failed artifacts. The three
valid training groups were never stopped or restarted. An ignored adoption
manager (SHA256 `b2b0898a8e4ecfc4a307b9199836f3e24108c513b50095c9aad950a1086448f4`) monitored
their unchanged groups and ran a fresh Fourier15 retry on GPU2 at
`full/fourier_pose15_retry2/bonn_synchronous2`. Its own source pins and all
training/evaluation pins were verified. The adoption manager exited after all
seven evaluations completed. Other users' processes were untouched.

`accepted_runs.json` maps canonical arm names to actual accepted paths. Its
original top-level status is stale `pending`; each record is `complete` and
the final controller state/analysis establishes completion. It is retained
unaltered. Adopted process return codes are null, not fabricated zero: complete
checkpoint/manifests, terminal logs and evaluator artifacts establish those
three runs' completion. The new Fourier15 retry returned0. The aborted
scheduler state is not the final completion authority.

| Arm | Observed accepted-run wall s | Sampled own-process-group NVML peak MiB |
| --- | ---: | ---: |
| GMM pose0 | 2324.6908 | 15392 |
| GMM pose15 | 2387.2646 | 15354 |
| Fourier pose0 | 2501.5287 | 14268 |
| Fourier pose15 retry2 | 2027.1980 | 15626 |

These are concurrent hardware observations, not an isolated speed comparison.
The Fourier15 retry ran alone on GPU2 while other runs shared resources; GPU3
also carried an unrelated external process. Failed Fourier15 attempt cost is
retained separately and excluded from the accepted-run times above. NVML
sampling is not PyTorch peak allocated memory. The post-matrix runner repair
raises admission headroom and isolates independent failures; that repair was
not retroactively used to produce these four runs.

## Fig1 remains a dynamic-map failure

The final native control contains96 unmodified render passes: four arms,
times209/210, shared GMM0 source camera and one fixed novel camera, native
widths512/1024, and separate joint/static/dynamic passes. Novel C2W offset is
translation(.04,-.025,-.07)m relative to the source. The novel view has no
ground truth. Every pass has its own occlusion; standalone passes must not be
added to reconstruct the joint pass. Full images and the same right-side ROI
are provided. None of the four arms removes the stretched right-edge human
artifact. The static branch is comparatively clean and the dynamic branch
contains the artifact at both resolutions. It is not a layout or upsampling
error; replacing GMM and enabling prebirth have not fixed it.

Dynamic maximum axis standard deviation during final refinement:

| Arm | Before-final max m | Final max m | Final count with axis std >1m | Final count >10m |
| --- | ---: | ---: | ---: | ---: |
| GMM pose0 | .669151 | 14.706228 | 27 | 1 |
| GMM pose15 | .927187 | 36.735656 | 14 | 3 |
| Fourier pose0 | .876141 | 13.588519 | 18 | 3 |
| Fourier pose15 | .780900 | 17.919637 | 13 | 2 |

The online screen-radius correction is present in every arm, but final_refine
has no pruning or scale safeguard. This identifies an unresolved geometry
failure alongside stale support. A previous scale-only control also retained
the ghost, so scale limiting alone is not a validated complete repair. The
historical unknown/offscreen observations must not be converted to evidence of
disappearance or used to justify unconditional deletion. Per-Gaussian support
state, motion validity and reappearance association remain future mechanisms.

## Native camera derivative diagnostic

`review_artifacts/camera_gradient_fd_20261031/native_result/report.json`
checks the existing rasterizer's RGB-only SmoothL1 camera gradient against
central finite differences at two saved final-map nodes109/209. It uses fixed
static depth-supported pixels, known small perturbations and the actual
`update_RT(exp(delta) @ W2C)` convention; no optimizer step or GT fitting.
At finite-difference epsilons1e-3 and1e-4, translation direction cosine is
above.999965 and the minimum rotation direction cosine is.999847. Negative
gradient steps lower the local RGB loss. Magnitudes are not exact matches;
small components are sensitive to raster boundaries. Map, camera, offsets,
existing gradients, Adam and checkpoint hashes remain unchanged. This supports
the local RGB update direction at those two nodes, not all online geometry or
the detached-denominator RGB-D surrogate. No simple sign-error explanation was
found; the experiment does not prove why online prebirth regresses.

## Evidence and publication artifacts

All relative paths below are in the unified worktree:

- `Outputs/temporal_pose_matrix_20261031_r2/`: immutable runs, failures,
  commands, effective configs, source pins, trajectories, timings and memory.
- `review_artifacts/temporal_pose_20261031_r2/final_analysis/analysis.json`:
  complete independently recomputed quality/trajectory/scale analysis, with
  associated GT/support and raw metric provenance. Every full-source protocol
  is explicitly labeled offline-filled. Native historical unaligned evo logs
  are preserved and excluded from the formal SE(3) result.
- `review_artifacts/temporal_pose_20261031_r2/fig1_final_four_arms/`:
  complete native-render manifest, raw float arrays and48 diagnostic figures.
- `review_artifacts/temporal_pose_20261031_r2/publication_final/`:
  7.2-inch vector PDF/SVG,800dpi PNG quality/cost figures and whole-image/ROI
  comparisons for all three passes. Manifest records source hashes and exact
  values. Cost figures carry concurrency and failed-cost limitations.

The historical14-suite scenes plus balloon439 are complete under their old
GMM runtimes, including continuation directories for sitting_xyz1260,
walking_xyz858 and walking_rpy908. These15 scenes are not Fourier benchmarks.
The difficult Sync1 frontend bootstrap failure also remains separate: this
Sync2 map-only experiment does not repair its source trajectory.
