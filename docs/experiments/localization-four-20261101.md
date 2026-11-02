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


## Completed full experiments — 2026-11-01

The execution source was sealed `468961019634b969be1b5d1167d3b26ca5d4dea3`. All18 fresh full online runs,36 complete source-camera reconstructions and3 future-map geometry trajectories completed. The controller exited with real rc0. Three full future-map-camera renders and three actual checkpoint-active training-node renders subsequently completed under the same seal. `final_experiment_receipt.json` verifies all63 actual worker exits and absence of live owned process groups.

Every run retained seed43, init1050, per-node50 and automatic final4500 (iso0), GMM and restored screen-radius retention. Actual effective depth mode was `hybrid`, using rectified measured depth for the geometry evidence. The final per-node mapping journals and manifests match this budget; this is execution-log evidence, not an independent optimizer-step trace. Different keyframe policies can produce different node counts and total online iterations.

All online values below use the exact six-arm tracked-frame intersection and rigid SE3 alignment with scale1. Full source values use every actual frame after offline filling. The geometry row in this table still describes its frontend source; its active mapper cameras are reported separately. PSNR uses the valid observed RGB-D region and per-frame averaging. Own-source PSNR renders each map at its corresponding frontend trajectory. The same common NT frame IDs are used within each scene.

| Scene | Arm | Common online ATE cm | Filled source ATE cm | Own all PSNR dB | Own common NT PSNR dB | Dynamic GS | Train s | Peak NVML MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bonn_synchronous | baseline | 46.9217 | 22.7127 | 29.9707 | 27.6534 | 26531 | 2111.5 | 11950 |
| bonn_synchronous | bootstrap | 51.4420 | 20.7500 | 30.0399 | 27.7209 | 27035 | 2157.5 | 11660 |
| bonn_synchronous | ba_weights | 42.4367 | 18.6063 | 30.0315 | 27.9962 | 26975 | 2291.1 | 12720 |
| bonn_synchronous | geometry_window | 47.3555 | 23.5769 | 27.8673 | 26.1999 | 26736 | 2536.8 | 11964 |
| bonn_synchronous | information_keyframes | 79.8088 | 42.4200 | 30.2550 | 27.9607 | 25573 | 2431.3 | 12628 |
| bonn_synchronous | bootstrap_ba_weights | 45.6490 | 19.3225 | 30.0678 | 27.9390 | 26368 | 2590.8 | 12758 |
| bonn_synchronous2 | baseline | 0.5678 | 0.5264 | 35.4614 | 34.2790 | 9802 | 2468.6 | 11200 |
| bonn_synchronous2 | bootstrap | 0.5450 | 0.5341 | 35.4432 | 34.3346 | 9771 | 2555.9 | 12102 |
| bonn_synchronous2 | ba_weights | 0.5365 | 0.5348 | 35.5409 | 34.3479 | 9872 | 2638.5 | 12540 |
| bonn_synchronous2 | geometry_window | 0.5680 | 0.5265 | 23.7953 | 23.7968 | 13254 | 2428.2 | 11900 |
| bonn_synchronous2 | information_keyframes | 0.5815 | 0.5265 | 35.4813 | 34.3473 | 9351 | 2485.3 | 11208 |
| bonn_synchronous2 | bootstrap_ba_weights | 0.5096 | 0.5254 | 35.5493 | 34.4297 | 9385 | 2651.3 | 12566 |
| bonn_placing_nonobstructing_box2 | baseline | 2.0517 | 1.9842 | 32.2059 | 31.7292 | 9916 | 3299.8 | 12400 |
| bonn_placing_nonobstructing_box2 | bootstrap | 2.0541 | 1.9762 | 32.1057 | 31.7133 | 8571 | 3304.6 | 12820 |
| bonn_placing_nonobstructing_box2 | ba_weights | 1.8920 | 2.1009 | 32.1607 | 31.7790 | 8186 | 3640.2 | 13524 |
| bonn_placing_nonobstructing_box2 | geometry_window | 2.0520 | 1.9839 | 25.0384 | 24.8734 | 10918 | 3611.0 | 12288 |
| bonn_placing_nonobstructing_box2 | information_keyframes | 2.0150 | 2.2554 | 31.8317 | 31.4855 | 7211 | 3575.7 | 12952 |
| bonn_placing_nonobstructing_box2 | bootstrap_ba_weights | 1.8900 | 2.0881 | 32.2914 | 31.8444 | 9749 | 3733.8 | 13570 |

Common online support: Sync262/332 (233 actual1s pairs), Sync2 259/358 (230 pairs), Box2 613/677 (584 pairs). Full-source1s pair counts are303/329/648. The target is1.0s with0.03s tolerance, using real associated RGB timestamps.

Common NT frame counts are bonn_synchronous: 122, bonn_synchronous2: 162, bonn_placing_nonobstructing_box2: 256. They are the complement of the union of all six actual training-node sets. These pools differ from historical P0 and are not relabeled as its heldout set.

Cross-run `common_source` renders instead place each map at the baseline filled camera trajectory. Even with a common first anchor, world-frame drift, pose differences and map deformation affect those images. This is a cross-run camera diagnostic, not a pure pipeline reconstruction ranking. The final report shows own-source and this diagnostic separately.

### Candidate interpretation

BA conflict weights are the strongest standalone next candidate for online translation: common-support ATE fell by about9.6%,5.5%,7.8% on Sync/Sync2/Box2. Rotation RPE slightly worsened on Sync2 and Box2, while filled-source ATE worsened on those two scenes. Reconstruction PSNR remained close to baseline, but depth/LPIPS do not show uniform gains. The bootstrap+weights combination is another candidate: its online ATE is strongest on Sync2/Box2, with small own-source PSNR changes. No multi-seed stability or significance claim is supported.

Bootstrap alone changes only11 initial poses and is followed by the original BA; it is not a persistent measured-depth factor. It worsened Sync online ATE. Information selection worsened Sync localization substantially and does not justify replacing baseline keyframe policy. Its static-motion statistic is not a Fisher-information estimate; candidate selection, retention and edge ordering remain coupled in this arm.

The current mapper geometry window is not selected for deployment. On identical checkpoint node IDs, source-to-active ATE in meters was0.242201 to0.244885 (Sync187 nodes),0.005568 to0.012139 (Sync2 196), and0.020255 to0.025925 (Box2 378). This is distinct from its unchanged one-way frontend source. The same-map source-to-active training-node valid PSNR was29.1384 to36.2668,23.7940 to34.6248,25.1484 to31.0319dB. Better fitting at actual training cameras does not establish localization or heldout improvement.

The separate future-final-map full-frame camera renders reached26.4857/25.6680/25.9118dB. These independently optimized offline cameras are neither causal tracking nor the saved online active training-node cameras. They are never substituted into the primary table. Sync window logs retain33 numerical invalid-SE3 fallbacks; this limitation was not silently fixed mid-batch.

### Localization diagnosis and untested directions

Sync has small real translation (GT centered RMS9.648mm, path99.038mm) and nonzero rotation. Source and online estimates contain much larger spurious motion. Its fitted Sim3 scale0.011813 is not proof of a uniform84.65x scale error: independently measured shape correlation is only0.281, and shrinking a mismatched trajectory approaches a constant-center explanation. Primary results therefore retain scale1.

Large local-to-keyframe jumps and later changes to persistent keyframe poses were observed. Code and saved artifacts agree on W2C/C2W and first-anchor conventions; no definite gauge reset or transform-direction bug was found. Contemporaneous scratch initial/final poses and reference-pose versions were not logged, so individual jumps cannot yet be decomposed into scratch error and BA corrections. The filled source also remains inaccurate on Sync.

Further work should first instrument and reduce small-motion false motion and local/keyframe inconsistencies, then test persistent reliable measured RGB-D relative factors inside local BA. A subsequent mapper experiment should use trusted static RGB-D/render support with an explicit source-gauge anchor, rather than interpreting a lower nearest-Gaussian-center objective as pose accuracy. These are untested proposals; this batch contains no additional algorithm experiments.

### Evaluation compatibility and execution provenance

The formal batch used frozen external evaluation protocol v2 because registered Bonn GT rotations have small numerical non-orthogonality (Box2 max1.571315e-4). All three GT rotation arrays receive the same SVD SO3 projection; translations are bitwise retained. Gross errors/reflections are rejected; estimated pose validation stays strict. GT values enter evaluation only. After all63 workers exited, the same helper was integrated into the native evaluator with actual integrated-native file provenance. The training algorithms remain byte-identical to the execution seal. The final CPU suite ran399 tests:360 passed,39 environment-dependent skips.

Three old manual rc=-15 interruptions and six systemd service lifecycle interruptions remain separately recorded. The latter have no real exit code or end/wall timestamp; no values were fabricated. The failed finite admission service is retired. Recovery and supplements use the verified persistent session. All successful runs have real rc0, wall time and sampled NVML evidence. Costs mix concurrent execution and retries and are not isolated method-speed measurements. Missing incident end times prevent a complete concurrency proof from worker intervals alone; the launch/admission evidence is retained.

### Final artifacts

- `final_experiment_receipt.json`:63 actual successful native exits and execution source seal.
- `core_summary_20261101/`:18-row detailed CSV, full scopes and historical interruptions.
- `core_provenance_20261101/`:57-stage costs and provenance;9 historical interruptions preserved.
- `final_comparison_v2_readable_20261101/`:standalone PNG/PDF,18-row own/common metrics CSV, two separate geometry supplement tables and file hashes.
- `analysis/independent_pose_audit/run_20261101T204027_119095Z/`:18-run/75-scope independent NumPy reproduction; `common_causal_export_v2/` holds online CSV and PNG/PDF.
- `analysis/final_training_evidence/`, `analysis/config_comparability/`, `analysis/activation_summary.md`:actual18-run iteration/hash/configuration and activation evidence with limitations.
- `analysis/final_code_validation/`:final CPU suite and three-scene integrated-native parity evidence.
- Adjacent `localization_four_methods_20261101_active_camera_render_supplement/` and `localization_four_methods_20261101_active_training_nodes_supplement/`:six immutable native render attempts and separate verified summaries.
- `flow4d_reference_v2.json`:historical Flow4D reference under matched reader/timestamps; historical source/native/calibration execution is not fully sealed, so it is not a new controlled baseline run.

Existing prospective protocol and historical records above are retained as evidence. The fixed novel-view ghost investigation stays retired.

## User selection for subsequent work — 2026-11-02

The user selected `bootstrap_ba_weights` as the main configuration. This is a
workflow decision after the completed matrix, not a new experiment or a claim
that the combination wins every metric. In particular, BA weights alone still
has better common-online ATE on Sync. The selected combination's common-online
ATE cm / own full valid PSNR dB is 45.6490 / 30.0678 (Sync), 0.5096 / 35.5493
(Sync2), and 1.8900 / 32.2914 (Box2).

`configs/flow_droid/accepted_20261102/<scene>.yaml` directly inherits the exact
tested combination for the three completed scenes and changes only
`data.output`. Control arms, experiment source seal and archived results are
not modified. `README_EXECUTION.md` and the workspace activation script now
point to this complete worktree. Online mapping still automatically invokes
the same backend's final4500; GMM, retention and source/active ownership remain
as tested. No new GPU run is part of the selection.

The Flow4D frontend source comparison and unimplemented fusion options are in
`flow4d-frontend-integration-20261102.md`. They are not enabled by the selected
configuration.

Selection validation: the workspace activation gate loaded all three new
entries, validated them and compared their effective configurations to the
tested arms. Excluding inheritance metadata and output directory, all matched
exactly. `bash -n scripts/activate.sh`, normal/empty-CUDA `--show-env`, and the
complete activation passed. The CPU suite ran399 tests in14.971s:360 passed,
39 environment-dependent skips. Evidence is
`/tmp/flow-droid-accepted-bootstrap-ba-20261102-activation.log`. No native
algorithm, loss, optimizer or pretrained weight changed during selection.
