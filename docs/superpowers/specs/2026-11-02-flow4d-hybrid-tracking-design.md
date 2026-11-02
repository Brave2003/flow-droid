# Flow4D-inspired hybrid tracking validation

The user approved execution of the integration assessment in
`docs/experiments/flow4d-frontend-integration-20261102.md` and authorized GPUs
1,2,3, at most two owned tasks per card. Start at accepted c31d413. Use the
existing complete isolated worktree; do not split the runtime across branches.

## Goals and approaches

Evaluate the accepted bootstrap+BA combination, per-input optical-flow
initialization, causal static-map RGB-D camera refinement, and their
combination on complete Sync332, Sync2358 and Box2677. The two mechanisms
are individually ablated before interpreting the combined result.

The accepted bootstrap is startup-only. Extend flow initialization to every
input after a preceding tracked pose is available, using existing reliable
measured-RGBD/bidirectional RAFT rigid evidence rather than a second fragile
twist/flow-convention port. This borrows Flow4D's per-frame initialization
policy; it is not an exact reproduction of its IRLS estimator. Full frontend
replacement or map-to-DROID feedback is not selected.

For static-map tracking use the mapper process, a typed synchronous per-frame
request before the current frame's ordinary mapping event, and a temporary
camera. Begin from the immutable current causal DROID pose. Freeze map
parameters/offsets/GMM/Adam; optimize only that camera using the existing
fixed-support RGB-D optimizer for 15 iterations. No final map is used.
No exposure optimization in the first ablation. This extends the old
mapper-node prebirth scope to every tracked input; its earlier failures
remain negative evidence and no gain is presumed.

## Contracts and fixed choices

- Preserve U/affine/DINO, keyframe policy and local BA iterations. Loop closure,
  online global BA and final BA stay off. No map-to-DROID feedback.
- Dedicated `/home/zhaoyong/miniconda3/envs/flow-droid/bin/python` and existing
  native libraries/weights. Flow4D reference stays read-only.
- GMM, screen-radius pruning off, init1050/per-node50/automatic final4500 iso0,
  seed43, hybrid depth and accepted calibration remain fixed.
- A new `tracking.localization_experiments.flow_init` flag defaults false.
  Use the immediately previous input's final tracked W2C when available.
  Retain warmup/bootstrap and legacy seeds when unsupported.
- Evidence maps source camera to target camera; compose `T_current_from_prev
  @ W2C_prev`. Do not reuse normalized-grid flow conversion.
- Bound relative translation to at most 0.01 m and rotation to at most 0.1 deg,
  scaled by finite reliable static image coverage in [0,1]. Bounds must never
  amplify small motion. These are prospective Flow4D-inspired defaults,
  not GT-selected thresholds. Record raw/applied norms.
- A new `mapping.flow4d.causal_pose_iterations` defaults 0; formal refinement
  arms use 15. It requires causal tracking and the Flow4D mapper, and is
  incompatible with old prebirth/geometry/pose-window/pose-feedback options.
- `refine_frame` messages own CPU C2W/source/uncertainty data and a frame ID.
  Warmup still receives a record with no invented tracked pose. Every input
  has one response/record. Typed ACKs never mutate shared DROID video.
- Capture a non-KF's existing scratch uncertainty before temporary-slot
  restoration and clone a current KF's uncertainty before ACK. This is the
  causal solver's inherited uncertainty, not a newly optimized flow mask.
  Missing/nonfinite masks stay unknown; never substitute all-static support.
- Refined rows use `frame_id`, `source_status` (original causal status),
  `status` (warmup/failed/fallback/refined), `source_c2w`, `c2w` (selected
  result, source on fallback), `map_information_horizon`, `map_version`,
  `available_frame_id`, and a nested `refinement` diagnostic dictionary.
  `refined_metadata.json` records online journal completion independently of
  final4500; a complete experiment still requires the final manifest and rc0.
- Map information horizon includes training frames AND source-pose/mask
  revisions. It must be strictly before the current frame. Record horizon,
  map version, source/refined pose, accepted/fallback reason and timings.
- Keep immutable online source/refined journals. For later node insertion,
  transport the saved left camera correction `C_f=A_f @ inv(S_f)` to the
  current mapper source `S_f_new` as `C_f @ S_f_new`, matching existing
  revise_source_pose ownership. Store causal S_f separately. This delayed
  active camera is not relabeled as the immutable online refined pose.
- Refinement must preserve map values/optimizer state. An unsafe/unknown map
  or unsupported optimizer solve returns the original source pose, with
  coverage retained and an explicit fallback. Genuine exceptions propagate.
- Disabled paths retain legacy ordering and do no additional RAFT/render work.

## Validation and acceptance

Meaningful CPU regressions cover transform direction, nonamplifying bounds,
every-input/ordinary-frame wiring, scratch restoration, typed pipe ordering,
strict map information horizon and delayed source/active correction transport.
Native 160-frame gates with automatic final20 verify actual camera gradients,
nonzero mechanism activation, frozen-map invariance and process completion.
Then seal source/config/native/weights before all12 full runs. Keep failures
and real worker exit status; never edit sealed source during full execution.

Evaluate native reader GT under the existing uniform numerical SO3 protocol,
SE3 scale1 ATE, true1s RPE and same tracked-frame intersections. Report
original causal source, independent refined output, filled offline source and
mapper source/active separately. Include fallback/coverage and added latency.
Reconstruction uses 24 full renders: own_source and selected_online_mixed
for ALL four arms on all three scenes, each with its own map. In the mixed
family, tracked controls use their causal source and refined arms use the
selected refined result, including source fallback. Only untracked inputs
use that same run's offline-filled source. Retain explicit per-frame origins
and label the mixed adapter. Common nontraining IDs are the complement of
the union of all four maps' training IDs. No future-filled pose is reported
as an online observation. Report raw/expected depth, PSNR,
SSIM/LPIPS, dynamic/static counts, work, time and sampled owned NVML peaks.

## Non-goals

No ghost/opacity/deletion/deformation work, GT tuning, Fourier switch,
frontend state overwrite or new global BA. No claim of universal or
statistically significant gains from these three single-seed scenes.
