# Four localization methods: authorized experiment design

The user approved trying all four proposed localization approaches and running
on physical GPUs1,2,3, at most two owned jobs per GPU. GPU0 and other users'
processes are excluded. Fixed-novel-view ghost suppression is out of scope.

## Baseline and methods

Continue the complete GMM implementation at8ed1dad (runtime92a19fa), in this
existing isolated worktree. Preserve the accepted P0 and all historical outputs.
New tracking switches are default-off under `tracking.localization_experiments`.
New mapper switch is default-off `mapping.flow4d.geometric_pose_window`.

1. Robust initialization: fit a metric rigid camera transform to measured
   RGB-D/RAFT correspondences, with outlier and spatial-coverage checks, before
   first DROID BA. Preserve first-pose gauge; no GT or future input is consumed.
2. Geometric BA evidence: camera-compensated flow, forward/backward consistency,
   valid measured depths and occlusion checks calibrate existing BA weights.
   Unknown evidence preserves the original weight. Keep original uncertainty,
   affine and DINO training untouched. Apply during initialization and local BA.
3. Mapper small-window geometry: freeze the existing map and dynamic motion;
   optimize active cameras with static geometric correspondence residuals and
   bounded relative corrections before continuing mapping. Keep source separate,
   do not feed corrections into DROID. Report actual full-frame optimized output
   separately from source, rather than substituting node-only metrics.
4. Information keyframes: use reliable static support and image coverage for
   candidate motion/retention, with existing forced-frame fallback and graph
   connectivity safeguards. Keep global/loop BA disabled and record graph work.

## Prospective matrix and acceptance

Scenes: bonn_synchronous (332), bonn_synchronous2 (358),
bonn_placing_nonobstructing_box2 (677); use complete actual reader support.
Arms: baseline, bootstrap, ba_weights, geometry_window, information_keyframes,
bootstrap_ba_weights. Seed43 for every arm. This is18 full online runs, not
prefix-only pilots. Online1050/50, automatic same-backend final4500/iso0,
GMM, screen pruning off, prior new opacity/flow-mask mechanisms off. Each arm
changes only its named mechanism; the combination is an explicitly separate arm.

All methods and their switches must be integrated into one sealed source before
the formal matrix. First run meaningful CPU tests and native short integration
checks. Smokes are not formal accuracy results. Failed attempts retain their
real status; repair/retry at new output paths, never fabricate successful exits.

Full-run evidence: source and effective-config hashes, seed, exact inputs,
run process identity/return code, final-refine completion, full filled source
trajectory, independent SE3 scale1 ATE, time-based translation/rotation RPE,
mapper node and all-frame refinement trajectories where applicable, valid/full
RGB PSNR, SSIM, LPIPS, raw/expected depth, Gaussian counts, work/timing and
sampled peak memory. Distinguish causal online estimates, offline filling and
future-map refinements. Ground truth is evaluation-only. Compare reconstructions
both on each run's source and the common baseline source cameras; common heldout
support is the complement of the union of the arms' training frame IDs.

Completion requires all18 runs and evaluations, an evidence-backed per-arm
table, failures/limitations, reproducible commands and a final summary after
all required experiments finish. No claim that a proposed method must improve.

## Work ownership

Tracking geometry implementer owns new rigid_geometry/geometric_frontend
modules and their tests. Mapper implementer owns geometric_pose_window module,
its backend hook and tests. Harness implementer owns new matrix runner,
evaluation/collection scripts and configs. Root owns upstream frontend,
factor-graph, motion-filter integration, information-keyframe module and tests.
No worker commits shared changes or launches GPU jobs without root assignment.
