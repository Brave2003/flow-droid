# Flow4D-inspired hybrid tracking matrix — 2026-11-02

Artifact root (`$M` in commands): [localization_hybrid_tracking_20261102](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102). Generated evidence remains outside Git.

All 12 full training jobs and 24 native renders completed with recorded return code 0. The first independent V4 full audit passed at collection HEAD 814e6bc. Whole-branch source review through0286c1a is complete with one minor reproduction-command correction addressed here. The post-commit requirement below binds final acceptance to the actual committed HEAD.

The full four-arm matrix supports **keeping the accepted frontend bootstrap+BA default**. Flow-only lowers online source ATE on Sync, changes Sync2 very little and worsens Box. Camera15 selection increases ATE relative to each map arm's own immutable source in all three scenes. Map15 and combined lower reconstruction PSNR on the common nontraining support in both camera families for all three scenes. These are complete selected scenes at seed 43, not all Bonn, repeated-seed significance or a universal verdict on Flow4D.

## Configuration and mechanisms

All arms retain accepted frontend bootstrap and BA weighting, U/affine/DINO, keyframe/local BA policy, hybrid depth, calibration, GMM and Gaussian retention. Loop closure, online/final global BA remain off. Ghost/Fourier/deletion alternatives remain retired. Full Sync (332), Sync2 (358) and Box (677) use stride1, seed 43, init1050/per-node50/automatic final4500, final isotropic weight0. The accepted profiles are `configs/flow_droid/accepted_20261102/{bonn_synchronous,bonn_synchronous2,bonn_placing_nonobstructing_box2}.yaml`; the twelve matrix profiles inherit these without retuning.

| Arm | Per-input `flow_init` | `causal_pose_iterations` |
| --- | --- | ---: |
| accepted | false | 0 |
| flow_init | true | 0 |
| map_refine | false | 15 |
| combined | true | 15 |

Both new switches default disabled. The per-input seed reuses robust measured-RGBD/bidirectional-RAFT rigid evidence and composes `T_current_from_previous @ W2C_previous`, then the normal frontend solve/BA runs. Reliable static coverage scales nonamplifying 0.01 m/0.1° caps; unsupported inputs retain bootstrap/legacy seeds. This is **Flow4D-inspired, not its exact IRLS estimator**.

Camera15 queries a strictly past static map before the current input's mapping event, freezes map/GMM/offset/Adam state and optimizes only a temporary camera from the immutable causal DROID pose. It returns a separate selected camera or exact source fallback; no map-to-DROID feedback exists. The fixed-support objective is 95% scaled RGB/5% depth, without exposure or soft source/motion prior. Source initializes and bounds the solve. Mapper `pose_window=0`, `prebirth_pose_iterations=0` and `geometric_pose_window=0` remain distinct from enabled frontend BA.

A selected correction can still affect reconstruction: save `C=inverse(P_selected) @ P_source` from immutable C2W, then initialize a delayed mapper camera using `C @ W_mapper_source`. Revisions retain this correction. Births and map training therefore receive corrected active cameras despite one-way tracker separation. Correct composition does not guarantee that an old correction remains useful after delayed source revisions.

## Support and numerical protocol

| Scene | All inputs | Common tracked | Actual 1 s pairs | Common NT | Common online∩NT |
| --- | --- | --- | --- | --- | --- |
| Sync | 332 | 262 | 233 | 145 | 116 |
| Sync2 | 358 | 259 | 230 | 162 | 118 |
| Box | 677 | 618 | 589 | 299 | 275 |

Main online results use the intersection of all four actual tracked-ID sets, retaining all tracked source fallbacks. Raw estimated matrices are unprojected. Only registered native-reader GT rotations undergo the agreed uniform nearest-SO(3) normalization; translations stay unchanged. Main ATE fits scale 1 SE(3), independently per trajectory. RPE uses explicit actual nearest-future 1 s±0.03 s timestamp pairs. Sim3 is diagnostic only; GT is evaluation-only.

Common NT is the complement of the union of all four actual checkpoint training-node sets, identical across both render families. It is not per-arm NT or the tracked intersection. `own_source` uses each run's complete offline-filled source cameras. `selected_online_mixed` uses that run's causal/selected cameras, including every source fallback, on tracked inputs and its own offline fill only on untracked warmup/failed inputs. Full mixed rendering is not pure online. Each arm owns its map and cameras; no cross-run common-camera or gauge ranking is made.

## Localization

All values below are RMSE. Full offline-filled ATE is a separate posthoc scope; it is not an online observation or comparable coverage substitute.

| Scene | Arm | Source common ATE cm | Selected common ATE cm | Selected 1 s RPE cm / ° | Full offline-filled ATE cm |
| --- | --- | --- | --- | --- | --- |
| Sync | accepted | 45.570520 | 45.570520 | 39.777311 / 6.262688 | 19.328755 |
| Sync | flow_init | 43.110002 | 43.110002 | 37.094011 / 5.807585 | 21.045543 |
| Sync | map_refine | 44.756396 | 44.785510 | 39.382842 / 6.127339 | 19.449253 |
| Sync | combined | 42.931917 | 42.954681 | 36.760636 / 5.660962 | 19.946464 |
| Sync2 | accepted | 0.509624 | 0.509624 | 0.795313 / 0.349959 | 0.525406 |
| Sync2 | flow_init | 0.505451 | 0.505451 | 0.785431 / 0.348137 | 0.524799 |
| Sync2 | map_refine | 0.509575 | 0.851580 | 1.332256 / 1.488404 | 0.525392 |
| Sync2 | combined | 0.505302 | 0.848272 | 1.358128 / 1.583688 | 0.524787 |
| Box | accepted | 1.892507 | 1.892507 | 2.163786 / 0.675799 | 2.087935 |
| Box | flow_init | 2.079569 | 2.079569 | 2.367961 / 0.681615 | 2.068836 |
| Box | map_refine | 1.892028 | 2.021907 | 2.319167 / 0.916644 | 2.087697 |
| Box | combined | 2.078896 | 2.220543 | 2.497138 / 0.840907 | 2.068761 |

Flow-only source ATE is 45.570520→43.110002 cm on Sync, 0.509624→0.505451 cm on Sync2 and 1.892507→2.079569 cm on Box (about 9.9% worse). Within map_refine and combined, selected ATE rises against the same arm's own source on all three scenes. Cross-arm source differences cannot be credited to map feedback, which is absent. Same seed does not prove identical random call or view-sampling histories.

[Primary trajectory CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/trajectory_metrics.csv) retains all own/common/online-NT and offline scopes. Actual saved mapper-node source/active metrics are separated in [saved mapper-node scope CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/mapper_node_scopes.csv); they cover saved nodes only and are not relabeled immutable online selected cameras. The earlier Box diagnostic's atan2 versus primary arccos raw-relative rotation convention yields at most 2.13e-5° aggregate RPE difference; prior exact values were reproduced without changing support or estimates.

## Reconstruction

Valid-mask PSNR dB below is the arithmetic mean of native per-frame `psnr_raw`: positive observed RGB and valid measured depth per channel. All-frame columns include training views. Full-image PSNR, full-image SSIM/AlexNet LPIPS and valid-depth raw/expected-depth L1 are retained in [primary reconstruction CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/reconstruction_metrics.csv) and separately in [complete reconstruction scope CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/all_reconstruction_scopes.csv).

| Scene | Arm | All own_source | All mixed | Common NT own_source | Common NT mixed |
| --- | --- | --- | --- | --- | --- |
| Sync | accepted | 30.058392 | 21.566308 | 27.880461 | 20.788657 |
| Sync | flow_init | 30.078906 | 21.462055 | 27.931184 | 20.683783 |
| Sync | map_refine | 29.132412 | 21.579002 | 27.178675 | 20.535402 |
| Sync | combined | 28.480119 | 21.323997 | 26.893811 | 20.239949 |
| Sync2 | accepted | 35.550002 | 34.737473 | 34.421347 | 33.896189 |
| Sync2 | flow_init | 35.464567 | 34.723814 | 34.357934 | 33.870501 |
| Sync2 | map_refine | 28.695357 | 30.704244 | 26.743418 | 27.088914 |
| Sync2 | combined | 28.494799 | 30.638048 | 26.400462 | 26.866367 |
| Box | accepted | 32.383882 | 31.215453 | 31.880087 | 30.846756 |
| Box | flow_init | 32.099687 | 31.055085 | 31.675896 | 30.740036 |
| Box | map_refine | 28.155528 | 29.625966 | 27.949201 | 28.639460 |
| Box | combined | 29.557813 | 29.972095 | 29.199991 | 28.979524 |

Flow-only common-NT own_source changes accepted by +0.050724/−0.063413/−0.204192 dB on Sync/Sync2/Box; mixed changes −0.104874/−0.025688/−0.106720 dB. This is mixed evidence with no new-default case. Map15 and combined lose common-NT PSNR in both families on every scene. In Sync2, map mixed 27.088914 versus accepted 33.896189 leaves 6.807275 dB loss, so rendering selected cameras does not remove the regression. Box common NT is the actual 299-frame four-arm complement: accepted 31.880087/30.846756 own/mixed, flow 31.675896/30.740036, map 27.949201/28.639460 and combined 29.199991/28.979524.

Accepted Sync2 own_source 35.550002 dB remains at the earlier selected baseline 35.5493 level. Historical Box old six-arm 613 versus current four-arm 618 online support differs; their ATEs are not naively interchangeable. All own/mixed comparisons remain whole-system comparisons using each run's cameras, not isolated map-only damage estimates.

The six-panel publication figure is available as [vector PDF](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/paper_matrix_figure_v1/hybrid_matrix_six_panel.pdf), [500-dpi PNG](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/paper_matrix_figure_v1/hybrid_matrix_six_panel.png) and [exact36 plotted CSV rows](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/paper_matrix_figure_v1/plotted_rows.csv). Top panels show fallback-inclusive selected-common ATE cm; bottom panels show both camera families on 145/162/299 common-NT IDs. Numeric labels are RMSE/mean aggregates, not significance. Root visually inspected the figure; no clipping was found.

## Activation, mapping work and resource evidence

| Scene | Arm | Flow accepted / attempts | Candidate / scratch flow seeds | Refined optimized / unchanged | Source fallback | Fallback reasons |
| --- | --- | --- | --- | --- | --- | --- |
| Sync | accepted | 0 / 0 | 0 / 0 | 0 / 0 | 0 | disabled |
| Sync | flow_init | 261 / 332 | 39 / 231 | 0 / 0 | 0 | disabled |
| Sync | map_refine | 0 / 0 | 0 / 0 | 20 / 0 | 242 | {"insufficient_static_support": 190, "lost_static_support": 2, "no_map": 46, "source_relative_pose_bound": 4} |
| Sync | combined | 261 / 332 | 39 / 231 | 31 / 1 | 230 | {"insufficient_static_support": 162, "lost_static_support": 16, "no_map": 46, "source_relative_pose_bound": 6} |
| Sync2 | accepted | 0 / 0 | 0 / 0 | 0 / 0 | 0 | disabled |
| Sync2 | flow_init | 258 / 358 | 31 / 230 | 0 / 0 | 0 | disabled |
| Sync2 | map_refine | 0 / 0 | 0 / 0 | 174 / 16 | 69 | {"insufficient_static_support": 14, "no_map": 46, "source_relative_pose_bound": 9} |
| Sync2 | combined | 258 / 358 | 31 / 230 | 173 / 13 | 73 | {"insufficient_static_support": 14, "no_map": 46, "source_relative_pose_bound": 13} |
| Box | accepted | 0 / 0 | 0 / 0 | 0 / 0 | 0 | disabled |
| Box | flow_init | 617 / 677 | 109 / 546 | 0 / 0 | 0 | disabled |
| Box | map_refine | 0 / 0 | 0 / 0 | 554 / 10 | 54 | {"insufficient_static_support": 13, "no_map": 34, "source_relative_pose_bound": 7} |
| Box | combined | 617 / 677 | 109 / 546 | 554 / 12 | 52 | {"insufficient_static_support": 12, "lost_static_support": 1, "no_map": 34, "source_relative_pose_bound": 5} |

Warmup counts are 70/99/59 per arm for Sync/Sync2/Box and are separate from tracked fallbacks. Source tracked keyframe/local counts are 31/231, 29/230 and 72/546 respectively; exact counts and all seed-status distributions are in [activation and fallback CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/activation_and_fallback_counts.csv). Zero flow attempts or map statuses denotes disabled mechanisms. Candidate/scratch counts are solve-path uses that may overlap on one input; final seed uses remain separate. Every formal train runs final4500; readiness activation is not used to discard valid negative full runs.

| Scene | Arm | Nodes / online steps | Births | Final Gaussian total / static / dynamic | Train wall s, shared | Sampled owned NVML MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Sync | accepted | 187 / 10350 | 26042 | 28098 / 1665 / 26433 | 2022.7 | 12660 |
| Sync | flow_init | 187 / 10350 | 21296 | 28088 / 720 / 27368 | 2032.6 | 13036 |
| Sync | map_refine | 187 / 10350 | 19647 | 27261 / 714 / 26547 | 2207.8 | 12834 |
| Sync | combined | 187 / 10350 | 24915 | 28552 / 1019 / 27533 | 2274.2 | 12642 |
| Sync2 | accepted | 196 / 10800 | 201283 | 32230 / 22452 / 9778 | 2013.6 | 12566 |
| Sync2 | flow_init | 196 / 10800 | 202017 | 32861 / 23819 / 9042 | 2014.4 | 12218 |
| Sync2 | map_refine | 196 / 10800 | 187198 | 30196 / 15706 / 14490 | 2224.4 | 12210 |
| Sync2 | combined | 196 / 10800 | 185620 | 30393 / 15390 / 15003 | 2267.7 | 12160 |
| Box | accepted | 378 / 19900 | 456476 | 124447 / 114504 / 9943 | 5160.1 | 13448 |
| Box | flow_init | 378 / 19900 | 455338 | 118033 / 109119 / 8914 | 13167.9 | 13598 |
| Box | map_refine | 378 / 19900 | 451867 | 119372 / 107409 / 11963 | 5577.8 | 13146 |
| Box | combined | 378 / 19900 | 451822 | 110857 / 99595 / 11262 | 7159.5 | 13412 |

Online steps include 1050 initialization. [recorded work counter CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/recorded_work_counters.csv) retains every online/final RGB-D/flow render, network/pair/upload, component-memory and refinement counter; [complete training evidence JSON](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/training_evidence_complete.json) retains full support, gradients, update/rejection, map-age, work-phase and Gaussian distributions. [latency distribution CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/latency_distributions.csv) separates source tracking, flow initializer, queue, handler and solver count/mean/median/p95/max/sum. [all36 stage resource CSV](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_report_draft_v2/all36_stage_resources.csv) gives all native training/render wall and sampled-owned-NVML observations.

The user explicitly chose continued shared GPU operation after other workloads were disclosed. All 36 native stages returned 0, no owned groups remain, and original controller closure is recorded. These concurrent wall times and sampled NVML peaks are descriptive; they do not measure isolated throughput or exact allocator peaks. Longer queue/wall time is not assigned to algorithm cost. GPUs1/2/3 used reviewed actual-memory admission and the two-task ceiling; no GPU0.

## Diagnosis, evidence and limits

Pinned within-arm diagnosis applies one source-fitted scale 1 SE(3) unchanged to source/selected. Despite lower RGB-D objective, 168/174 Sync2 and 416/554 Box map outputs worsen translation GT error by >0.01 mm, with support medians 60,489/88,829 pixels. Corrections actually alter 91/196 Sync2 map and 309/378 Box map insertion cameras. Some absolute orientation errors improve despite worse 1 s rotation RPE. The compact728-point scientific figure ([vector PDF](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/camera_objective_vs_accuracy_figure_v1/paper_compact/camera_objective_vs_accuracy_compact.pdf), [500-dpi PNG](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/camera_objective_vs_accuracy_figure_v1/paper_compact/camera_objective_vs_accuracy_compact.png), [caption](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/camera_objective_vs_accuracy_figure_v1/paper_compact/caption.tex)) and all favorable/unchanged cases remain retained in the [Sync/Sync2 diagnosis](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/negative_results_diagnostic_v1/report.md) and [Box diagnosis](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/box_negative_results_supplement_v1/report.md).

A supported hypothesis is that an imperfect static map and RGB-dominated, source-unregularized fit favor residual reduction over camera accuracy/temporal consistency, and transported corrections affect births/training. The evidence does not uniquely identify appearance/depth bias, support geometry, dynamic misclassification, sampling or optimizer behavior. The inherited U interpolation clamp on `w0` but not `w1` remained fixed in every arm; it can reduce support but does not explain all high-support regressions. This tests the implemented variant, not the exact Flow4D method. Future U repair, one source/motion prior or geometry-confidence change, sustained measured-RGBD local-BA factor and query/insertion isolation are candidates only; none is implemented/run here, and no new trial is launched.

## Source, collection and reproduction

Native experiments remain pinned to **3559dedeea6696f1e5bcb08ceec6a4c0913171b7**, accepted base c31d4139ef0471d5ec186be29b6445649a4b5d36. Clean same-path collection uses **814e6bc762418e5038c5bfadff96a24f60e5b4b9** after all native/controller closure. The reviewed exception changes exactly two harness files; 363 runtime files, producer/native renderer and scientific metric functions remain unchanged. The format compatibility uses the producer's matrix/quaternion codec only for expected render-camera validation; actual raw trajectory estimates remain untouched. Original source/input seals, weights/native libraries and 3559 complete-history bundle retain their original pins.

Primary CPU collection returned 0 in 109.098 s and emitted a completion receipt with 12 training, 24 render, 36 successful native exits and 0 owned live groups. Source seal SHA256 is `5c61eb2a6210fb9c9f1fed7cbe0497fde7360e05c9b7f4be834542dfaf675b29`; input seal `c9414b1db0abd65b1ba3680e2e091bdcf2e95210bee337afafd60664bc683611`. The genuine compatibility receipt is [collection compatibility receipt](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/collection_compatibility_814e6bc.json), SHA256 `e6fb77238c2212651ade85a4b7375e99506cc2b49fde3ff3b2aa32d6a808b200`. [primary completion receipt](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/completion_receipt.json) SHA256 is `38b30d31031c6841835d8ddfabf9c3da063b39d40a2357b522c9516a32490b7c`, collection HEAD 814. [primary execution report](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/execution_watch/primary_execution_report_v1.json) retains actual commands/rc, closure/provenance and preservation checks. The independent V4 audit below separately reproduced the scientific aggregates and provenance.

[Native preflight receipt](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/preflight/native_gates_receipt.json) includes three 160/final20 activation/gradient/strict-past gates and actual 15-update/17-render frozen-map invariance. Gate receipt SHA256 is `07ecd9c58fc68793e2863be183f4161e1dd58a375d6b8db17b5403b8eeee8dca`. [Exact clean 814 CPU verification](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_code_validation_814e6bc/full_cpu_receipt.json) discovered 476 tests: 437 passed, 39 existing environment skips, rc0, 24.008 s unittest; the log SHA256 is `48a65c376a845a8c7179db40c3e6e5bc84d73705402931940c637dbbd5c18edb`. Preflight/CPU checks and native quality scopes stay distinct.

```bash
cd /home/zhaoyong/code/Flow-Droid/DROID-W/worktrees/visibility-gmm-full-v2-20261101
PY=/home/zhaoyong/miniconda3/envs/flow-droid/bin/python
M=/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102

# Accepted policy reproduction uses physical GPU1, exposed as logical cuda:0,
# and a fresh output per scene, seed 43.
CUDA_VISIBLE_DEVICES=1 "$PY" run.py --config configs/flow_droid/accepted_20261102/bonn_synchronous.yaml --seed 43 --output /absolute/fresh/output/sync
CUDA_VISIBLE_DEVICES=1 "$PY" run.py --config configs/flow_droid/accepted_20261102/bonn_synchronous2.yaml --seed 43 --output /absolute/fresh/output/sync2
CUDA_VISIBLE_DEVICES=1 "$PY" run.py --config configs/flow_droid/accepted_20261102/bonn_placing_nonobstructing_box2.yaml --seed 43 --output /absolute/fresh/output/box

# Actual reviewed collection command form; documentation only, no rerun here.
CUDA_VISIBLE_DEVICES='' "$PY" scripts/run_flow4d_hybrid_matrix.py --collect --root "$M" \
 --collection-compatibility "$M/collection_compatibility_814e6bc.json" \
 --collection-compatibility-sha256 e6fb77238c2212651ade85a4b7375e99506cc2b49fde3ff3b2aa32d6a808b200
```

Full experimental launch/worker commands remain in the [immutable controller launch](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/controller_launch_3559ded.json) and attempt records, with3559 source provenance. The [preserved primary814 copies](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/execution_watch/primary_collection_814e6bc_v1) include eight top-level collection artifacts plus a [12-trajectory/36-literal-link archive](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/execution_watch/primary_evaluation_814e6bc_v1/evaluation_derived_and_links.tar.gz) without native target dereferencing; archive SHA256 `ad122a838e070af3c882c7825fdb0e6c326facc59deffb09a242641228a35896`, manifest `1d9bbd86f9d6b4df8bbef5e82b6d542da938467af08fc525ce71351c34ec60c0`. These permit later docs-only recollection without rewriting original evidence.

## Independent audit and final HEAD closure

The first genuine V3 full audit exited1 before scientific computation because its exact required-manifest enumeration omitted three actual pins: `flow4d/mapping.jsonl`, `flow4d/refinement.jsonl` and `flow4d/refinement_work.json`. The [failed V3 report](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/run_v3_20261102T093557_675384Z/audit.json) remains retained with SHA256 `e65d65cf1ccd8fcaf6717e39ad0381ba93d72f4db59c315edfde60b6c17d0bdd`.

The external V4 correction explicitly requires those pins while preserving exact set/path/hash checks, source/native/codec validation and every scientific computation/tolerance. The [independent scoped review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/audit_manifest_fix_v4/independent_review_v4.json) approved that boundary (SHA256 `0ef4b76b362eff89bf3dca0edb04e0bae7225b6fbe55a94e41a9366351d70f14`), and the [synthetic regression receipt](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/audit_manifest_fix_v4/green_v4_synthetic_suite_receipt.json) records38 passed tests, including56 new subcases. These preparation checks are distinct from the actual full audit.

The [actual V4 full audit](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/run_v4_20261102T095138_487225Z/audit.json) returned 0 and reports `status=passed`, no errors, all12 scene/arm records and 24 native renders,340 read-file pins,84 trajectory CSV rows and480 reconstruction CSV rows reproduced. Audit SHA256 is `be704e72427d9553bfd81dff52bba766f503784eb11725672ca0821d273652a4`. Its [settled postflight verification](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/execution_v4_20261102T095131_736840Z/verification.json) confirms clean unchanged814,0 live owned groups,108 trajectory scopes,2268 numerical checks and no scientific disagreements; SHA256 `ebbb9cc34bece4980740e3b4155cf573d503adfa5012411c95c7ccfd91b771f5`. The audit independently aggregates unchanged native per-frame image metrics; it does not rerun CUDA metric kernels or pixel-level rendering. Exact frame/pair IDs, tolerances and limitations remain in the report.

The [whole-branch source review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/review.json) covers `c31d4139ef0471d5ec186be29b6445649a4b5d36..0286c1aa5f94a2a717a317b5f510b3cd73427a75` and records `APPROVED_WITH_MINOR`:0 Critical,0 Important,1 Minor (M1). Review SHA256 is `c5c27023eb23f3aebb63bf72d82299f53df462162bc265ee163ea00781174166`. M1 is corrected in this docs-only wave by prefixing all three accepted `run.py` commands with `CUDA_VISIBLE_DEVICES=1`; inherited logical `cuda:0` configurations stay unchanged. The single scoped re-review record is expected under `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/scoped_rereview_v1/`; that record must judge this correction and the closure bookkeeping.

**Post-commit reconciliation requirement:** `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/source/final_acceptance.json` is the authoritative actual final-acceptance record once issued. It must bind the exact final HEAD, the one scoped re-review, actual final-HEAD CPU collection/compatibility tuple and completion receipt, the independent V5 full-audit command/return code/report/head, verified final source bundle, and SDD archive/hash/cleanup receipts. Require `completion_receipt.collection_head` and the final audit source state to match that exact HEAD. This requirement does not assert that those post-commit gates have run or passed. Preserve original814 collection/V4 audit and all historical failures. This docs-only wave retains the365 runtime bytes and test tree from814 and does not relabel the native3559 experiments.
