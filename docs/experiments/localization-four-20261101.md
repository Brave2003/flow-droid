# Prospective localization matrix — 2026-11-01

The user authorized all four candidates and requested one data summary after
all experiments finish. This document fixes the protocol before GPU execution;
it reports no native quality result. Fixed novel-view ghost suppression is out
of scope. Use the dedicated flow-droid environment and the complete isolated
worktree on branch work/localization-four-methods-20261101.

## Full matrix and independent mechanisms

Three complete associated RGB-D readers: bonn_synchronous (332 input frames),
bonn_synchronous2 (358), bonn_placing_nonobstructing_box2 (677). Each runs six
arms: baseline, bootstrap, ba_weights, geometry_window, information_keyframes,
and the separate bootstrap_ba_weights combination. Each fresh online run uses
seed43, init1050, per-node50, automatic same-backend final4500 with isotropic0,
GMM and screen_radius_pruning=false. Previous opacity/mask/deformation options,
old pose_window/prebirth, map feedback and global/final BA stay disabled.

Bootstrap uses only measured-depth/RAFT rigid evidence before the first BA,
with unchanged first anchor and atomic fallback. BA weights use reliable rigid
conflicts only; unknown pixels preserve the original weight. The geometry arm
adds three-camera robust static 3D map/multiview constraints and a soft relative
source-motion prior, freezing Gaussian/offset/GMM/Adam state. Information
selection uses distributed static camera motion, forced candidates, original
temporal connectivity and factor budget. All thresholds are prospective and
not selected from ground-truth errors.

## Support and evaluation

All arms record the existing causal tracking path with true warmup/failure
coverage. Report causal online, full source offline filling, mapper-node source
and active trajectories independently. SE3 scale1 is primary; Sim3 is labeled
diagnostic and may be unobservable. GT is the Bonn reader's native corrected
and first-associated-frame-normalized trajectory, not raw GT and not a claim
of compatibility with old shared-raw-GT comparison tables. Fixed-time RPE uses
actual associated RGB timestamps, one second with 0.03s tolerance and real
pair counts. Ground truth enters evaluation only.

Full reconstruction evaluations cover every reader frame, both each arm's own
filled source and a shared baseline filled source. Report valid-region and
full-RGB PSNR, SSIM, LPIPS, raw and normalized expected depth, Gaussian counts,
work/timing and sampled owned NVML peaks. Common nontraining views are the
complement of the union of all six arms' actual training node IDs.

The geometry arm additionally optimizes every actual input camera independently
against its frozen final static map. This is future-map offline pose-only
refinement, not causal localization, interpolation or map-to-tracker feedback.
Accepted/rejected corrections and unchanged-map hashes are retained.

## Execution and artifacts

The 18 training, 36 reconstruction evaluation and three offline trajectory
stages use a restart-aware controller with a fixed source/native/weight seal,
input file seal, owned process identities, real return codes and fresh attempt
directories. A failed child cannot count as completed even if a parent exits0.
GPU1/2/3 each allow at most one train plus one evaluation after memory admission.

Before the full batch, native Sync2 smoke configurations use 160 frames and
automatic final20, covering bootstrap+BA, geometry window and information
selection. Their quality is excluded from the full result table. Inspect real
mechanism activation, source/active ownership, finite pose updates, support and
full completion artifacts before sealing formal runtime source.

Artifact root:
`/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_four_methods_20261101`.
Native smoke evidence is in the adjacent localization_four_smokes_20261101.
Review/test logs are in review_artifacts/localization_four_20261101 and named
`/tmp/flow-droid-localization-four-*-cpu-20261101.log` files.
Run status and final per-experiment data are pending; preserve old evidence.
