# Fused reliability 2×2 — 2026-10-29

**Metric reconciliation:** on the user's requested full-image 640×480
protocol, all439 post PSNR is native 26.4771 dB, historical GMM 27.6193,
historical Fourier 27.7489, and new base/U/scheduler/both
27.5834/27.8004/27.5247/27.7744. The original 30.0710 dB native figure is
RGB-D-masked, not full-image. The substantial pre-stage baseline loss persists.
See [the complete reconciliation and diagnosis](fused-paper-reconciliation-2026-10-29.md).

Status: four live 439-input runs, own-map refinements and eight all439 evaluations completed. The execution worktree is `C:workspacefilestmpflow-droid-fused-reliability-20261029` at HEAD `9a5040f`, with uncommitted experimental changes. The main runtime is not merged.

The common baseline uses GMM temporal opacity, corrected Metric3D input focal, registered sensor depth filtered by local continuity, and learned fallback; it is hard-gated priority, not continuously learned reliability weighting. Both invalid sources result in missing depth. Four arms switch U evidence and scheme3 scheduling in a 2×2 design. The combined arm scores its evidence-augmented effective dynamic mask. Frontend U/affine/DINO/local BA are retained; no loop/global BA, map feedback, online DSSIM or surface birth. The full protocol and budgets are in [the experiment plan](../superpowers/plans/2026-10-29-fused-reliability-validation.md).

The first short 30-frame smoke failed at empty-map evaluation before frontend warmup; its log and output are retained. The 100-frame diagnostic smoke completed with sparse flow, low-memory mode, supported scheduler scores and actual replacements. It is not a quality result. Focused CPU tests cover the hybrid gate, missing depth, scheduler, real mapping-loop mock, full-image versus masked PSNR, exact frame count and common union. Cached pretrained AlexNet LPIPS loads successfully. Formal evaluation must use all 439 inputs pre/post and the actual four-arm training union.

Historical full439 comparisons found Fourier improved observed PSNR against its GMM control by 0.844 dB pre and 0.130 dB post, while U evidence improved it by 0.296 and 0.229 dB; U post expected depth worsened relative to its control. Scheme3 and scheme4 had mixed post-refinement appearance/depth tradeoffs. Their Linux artifacts are under `/tmp/flow-droid-s3-{control,candidate}{,-refine}` and the corresponding s4 paths; all four pre and four post checkpoint hashes were verified against the immutable scheme3/4 report. That report's Windows-style paths were transcription errors. Do not infer this fusion's result from those independent experiments.

The earlier sensor ATE comparison used an older focal baseline; later corrected focal reached about 0.028 m, so its full sensor gain cannot be added to the focal gain. The 140-frame sensor replay and isotropy forks are diagnostic. Pixel-footprint birth scaling and the withdrawn nearest-exact depth resize are distinct from focal correction and isotropy relaxation. Sparse flow and low-memory change actual work and transfer cost; neither historical evidence nor different concurrent loads establishes equal-cost speedup.

Fourier primarily changes temporal opacity/rotation, U evidence promotes supported motion while retaining unknowns, and scheme3 reallocates existing view work only when its effective motion mask and correspondence tests provide support. None proves a cause for a particular static-tail or expected-depth regression. Scheme4 birth is not included in this fusion.

## Historical measurements and metric boundaries

| Evidence | Measured comparison | Scope and qualification |
|---|---|---|
| Corrected Metric3D focal | input conversion ×1.28333; 439 filled-pose ATE 0.028160 m | Camera-intrinsics correction; single seed, not GT fitting. The native comparison uses different work and cameras. On diagnostic common60 140-frame pre runs, seeds 43/44/45 gave full PSNR 26.592/26.745/26.564 dB and SSIM .90429/.90615/.90383. |
| Registered sensor prior | 439 filled-pose ATE 0.075507→0.026340 m; translation RPE 0.008461→0.010837 m | Old learned focal baseline; the full ATE gain cannot be added to focal correction. The 140-frame replay's masked training-view PSNR 28.798→30.395 dB used uncontrolled birth sampling. |
| Added time observations | 140-prefix common76 masked PSNR 26.425→27.535 dB; raw depth 61.207→54.776 mm | Fixed-pose replay, 18×90 versus 64×25 with 2,580 versus 2,625 updates and different total work. |
| Isotropy 10→1 | same-start 1,500-step fork, common59 masked PSNR 29.732→29.872 dB, full PSNR 27.586→27.763 dB, SSIM 0.90471→0.90717 and expected depth 58.60→56.37 mm | Short-prefix fixed-map, identical sampled views; not a live all439 result. |
| Sparse flow / memory | 5,962→1,442 flow renders (−76%); mapping 140.3→140.6 s | 140-prefix fixed-pose pilot; no demonstrated wall-time gain. Low-memory changes graph/cache storage and transfer work. |
| Scheme1 Fourier | full-image observed PSNR candidate-control +0.844/+0.130 dB pre/post | Independent full439 pair and own common nontraining set. |
| Scheme2 U evidence | full-image observed PSNR +0.296/+0.229 dB pre/post | Independent full439 pair; expected depth worsens post versus its control. |
| Scheme3 scheduling | full-image observed PSNR +0.1456/+0.3003 dB pre/post; post raw/expected depth +0.399/−1.193 mm | Independent full439 pair. Its RGB-D-masked post PSNR was −0.0379 dB, a different metric with a different direction. |
| Scheme4 targeted birth | full-image observed PSNR −0.0356/−0.3321 dB pre/post; post raw/expected depth −0.274/+1.864 mm | Independent full439 pair. Its RGB-D-masked post PSNR was +0.0934 dB. |

The scheme3/4 headline masked PSNR fields exclude invalid depth and nonpositive RGB channels. Their full-image columns are the comparable mask convention to the earlier scheme1/2 full-image PSNR, but their different source, inputs and work still prevent attributing combined gains or claiming equal cost. Each result is one scene and seed unless otherwise stated.

The separate common59 18×90→64×50 observation comparison was masked PSNR 26.401→28.304 dB and full PSNR 24.868→26.085 dB; its work differed.

The current and historical scheme3 input roots are different Linux paths but contain the same 877 RGB/depth files by SHA-256; the camera configuration and rectified-depth setting also match. The new base full439 observed full-image PSNR is 23.4120 dB pre and 28.0252 dB post, versus the historical corrected-GMM control's 26.3525 and 28.0649 dB. This is a substantial pre-stage regression and near-recovery post. The hybrid prior, node selection, isotropy, sparse flow and other execution details differ, so this cross-study comparison does not identify a cause or establish a controlled benefit.

## Complete 439-frame results

Every pass contains exactly the unique frame IDs 0–438. All arms used the same 170 ordered training IDs, 9,500 mapping updates, and 1,500 identical refinement view lists; the actual union leaves **269** common nontraining inputs. Eight frames (431–438) use endpoint hold; 261 nontraining frames lie between the first and last node. The training-union SHA-256 is `33093d1dfb76c8bb8c2032656a11d01ec9f7d79ddd6c5e5071a3a2459a8dd4f0`; the lists are in the summary JSON.

The all-frame table uses full-image RGB PSNR/SSIM/LPIPS, valid-depth raw and expected L1 in mm, and mean opacity on valid depth. Before refinement observed RGB uses exposure; post refinement the raw and observed models coincide. Masked inherited PSNR fields remain separately labelled in each per-frame JSON.

| Arm / stage | Raw PSNR | Observed PSNR | Raw / observed SSIM | Raw / observed LPIPS | Raw / expected depth mm | Mean opacity |
|---|---:|---:|---:|---:|---:|---:|
| Base pre | 22.3731 | 23.4120 | .85143 / .85611 | .23485 / .23327 | 60.358 / 61.453 | .99755 |
| Base post | 28.0252 | 28.0252 | .92169 / .92169 | .13440 / .13440 | 35.613 / 40.028 | .99682 |
| U pre | 23.3521 | 24.5256 | .86488 / .86982 | .21190 / .21018 | 48.992 / 53.085 | .99600 |
| U post | 28.2647 | 28.2647 | .92399 / .92399 | .12877 / .12877 | 33.171 / 41.535 | .99523 |
| Scheduler pre | 23.3371 | 24.5226 | .86007 / .86636 | .21914 / .21728 | 49.182 / 51.924 | .99707 |
| Scheduler post | 27.9552 | 27.9552 | .92168 / .92168 | .13422 / .13422 | 34.758 / 43.160 | .99540 |
| Both pre | 23.2420 | 24.4269 | .85897 / .86464 | .22053 / .21814 | 50.086 / 53.627 | .99686 |
| Both post | 28.2564 | 28.2564 | .92293 / .92293 | .12914 / .12914 | 33.718 / 41.496 | .99542 |

Valid-depth opacity ≥0.5 is essentially 1.0 in every arm; mean opacity remains informative despite this saturation. Depth is measured against rectified sensor depth; expected depth divides rendered depth by opacity. LPIPS uses cached pretrained AlexNet on the full image and is lower-is-better.

| Arm / stage | Common269 observed full PSNR | Observed SSIM | Observed LPIPS | Expected L1 mm |
|---|---:|---:|---:|---:|
| Base pre / post | 23.2911 / 27.2616 | .85291 / .91387 | .23678 / .14253 | 62.443 / 41.294 |
| U pre / post | 24.2520 / 27.4468 | .86599 / .91538 | .21445 / .13749 | 54.088 / 42.926 |
| Scheduler pre / post | 24.2703 / 27.1483 | .86269 / .91370 | .22139 / .14286 | 52.715 / 44.446 |
| Both pre / post | 24.1846 / 27.3654 | .86093 / .91411 | .22171 / .13832 | 54.484 / 42.860 |

The 2×2 interaction `(both − U) − (scheduler − base)` is −1.2093 dB / +10.070 mm pre and +0.0617 dB / −3.170 mm post for all439 observed full PSNR / expected depth; on common269 it is −1.0465 dB / +10.124 mm pre and +0.0319 dB / −3.217 mm post. This is an interaction in one sequence and seed, not proof of a general synergy.

U alone gives the best refined all439 full PSNR, SSIM, LPIPS and raw depth of the four; base gives the best refined expected depth. Both is 0.0083 dB below U in refined full PSNR and 0.039 mm better in expected depth, while U is better on refined SSIM, LPIPS and raw depth. On common269 U has better appearance and both has 0.066 mm lower expected error. Scheduler alone improves its own pre stage versus base but its post is −0.0700 dB full PSNR and +3.131 mm expected L1 versus base, despite −0.855 mm raw L1. All four maps improve their own expected error through refinement. No arm dominates every requested metric, and these small post differences need repeats before a default is promoted.

Fixed temporal segments (0–109 / 110–219 / 220–329 / 330–438) list all439 observed full PSNR dB and expected L1 mm:
 
| Arm | Pre segments | Post segments |
|---|---|---|
| Base | 23.136/71.169; 22.842/57.250; 22.100/73.209; 25.590/44.025 | 28.425/44.758; 27.577/41.520; 27.342/46.938; 28.764/26.778 |
| U | 24.680/62.625; 24.374/51.461; 24.046/57.682; 25.007/40.456 | 28.372/47.100; 27.723/42.649; 27.596/46.348; 29.378/29.936 |
| Scheduler | 24.788/62.390; 24.321/50.501; 22.739/59.808; 26.258/34.843 | 28.283/48.311; 27.724/44.017; 27.236/49.025; 28.584/31.177 |
| Both | 23.697/66.034; 24.259/50.050; 24.721/56.648; 25.036/41.666 | 28.327/47.652; 27.813/42.273; 27.847/47.363; 29.046/28.579 |

The strong overall pre-stage regression relative to historical corrected GMM remains a priority for a controlled follow-up. The post expected-depth penalty and the late-segment tradeoff warrant checking opacity/depth conventions and static-surface coverage using the retained views; neither mean opacity nor tail-node replacement counts establish a cause. Additional controlled separation of hybrid input, isotropy and sparse work would be a hypothesis for later work, not a result or an authorized sweep here.

## Work, tracking and support

| Arm | RGB-D / dense flow renders | Sparse pairs | Backend / delayed RAFT calls | Mapping node seconds | Final static / dynamic Gaussians | Peak mapper Torch MiB | Temporal parameter MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 47,438 / 7,868 | 12,462 | 338 / 117 | 564.4 | 37,438 / 9,254 | 615.7 | .918 |
| U | 47,438 / 7,836 | 12,402 | 338 / 117 | 653.7 | 32,767 / 11,291 | 696.1 | 1.120 |
| Scheduler | 47,438 / 7,864 | 12,459 | 338 / 117 | 664.2 | 38,752 / 10,184 | 649.2 | 1.010 |
| Both | 47,438 / 7,874 | 12,453 | 338 / 117 | 674.3 | 36,431 / 11,910 | 715.1 | 1.181 |

The backend and delayed counts sum to 455 flow-network calls per arm; U evidence event records report no extra flow calls. The scheduler preserves the local selection constraints, but independently evolving windows produce slightly different aggregate flow work. Each refinement used 30,000 RGB-D renders, 7,466 flow renders and 11,197 sparse pairs. Refinement CUDA phase times were 419.9 / 425.3 / 424.6 / 349.1 s and peak Torch allocations 1.53 / 1.60 / 1.57 / 1.66 GiB, respectively. The first three refinements overlapped other work while the final refinement ran alone; sampled physical GPU 3 usage peaked at 18,161 MiB. Timing and workloads differ, so these measurements do not establish an equal-cost speedup.

Each arm has 53 keyframes and 117 delayed nodes. For completed observations,
the keyframe delay median/max was 45/128 frames and the delayed-node median/max
was 48/127 frames. The historical corrected-GMM run had 53 keyframes and
133 delayed nodes, 186 total nodes and 10,300 updates. These different temporal
workloads and delays are part of the cross-study comparison.

Scheduler-only scoring saw 1,002 views and 569 supported node/view scores, with 791 replacements from 2,704 attempts. Both saw 1,004 views and 669 supported node/view scores, with 954 replacements from 2,704 attempts. All scoring views were from iterations 28 and 32. For scheduler-only, supported views / replacements by the four current-node segments were 188/299, 187/250, 155/227, 39/15; for both they were 190/288, 187/254, 156/214, 136/198. These counters group by current node; selected views may be older, so late-node replacements do not demonstrate tail-image motion. Host scoring enqueue time was about 3.94 s per scheduler arm and selection host time about 0.20 s; separate CUDA scoring time was not measured. U and both event journals contain 2,535 evidence events and about 5.77 million promoted event-pixels each; repeated events are not unique pixels.

Own offline-filled 439-pose SE(3) ATE / translation RPE / rotation RPE were respectively 0.025993 m / 0.010612 m / 0.54326°, 0.025992 / 0.010612 / 0.54327°, 0.025992 / 0.010612 / 0.54328°, and 0.025991 / 0.010613 / 0.54327°. These are offline-filled poses, not causal online measurements. The final 53 keyframe ATEs are about 0.02651 m and use 52 consecutive keyframe RPE pairs. All alignment uses SE(3) with scale fixed at 1.

## Provenance and reproduction

All eight checkpoints report the same 39 training-source hashes, including `dynamic_view_allocation.py` SHA-256 `0990b88e282fd528662dd21719278f9a817c4f8052584dfb343166eb28b79a2e` and `metric_depth_estimators.py` SHA-256 `1a1dfbd8cf4db520ca7454dba2ae6936696edfec95fcaf181628b38779a43302`. Exact checkpoint hashes, stage tags, node IDs and source hashes are in `logs/checkpoint-audit.json`; effective configs and per-pass evaluator/config/trajectory hashes are retained in each run/evaluation. The RGB/depth manifest and weights/input metadata hashes are under `logs/`. The refinement view-sequence hash is `9421ba42046cfbb9b857b310bf808af3c633b1619648b75851a139da1a2c5315` for every arm. Runtime source remained frozen; later analysis-script revisions are separate.

The dirty worktree is `/home/zhaoyong/code/Flow-Droid/DROID-W/C:workspacefilestmpflow-droid-fused-reliability-20261029`, on branch `exp/fused-reliability-20261029` at HEAD `9a5040f`. For each config `fused_reliability_{control,u_evidence,scheduler,u_scheduler}.yaml`, use a fresh output directory and run:

```bash
CUDA_VISIBLE_DEVICES=3 LD_LIBRARY_PATH=/home/zhaoyong/miniconda3/envs/flow-droid/lib \
  PYTHONDONTWRITEBYTECODE=1 /home/zhaoyong/miniconda3/envs/flow-droid/bin/python \
  run.py --config configs/flow_droid/CONFIG.yaml --seed 43 --max-frames 439 --output FRESH_OUTPUT
```

The inline run saves `before_refine.pt` and its own refined `flow4d_map.pt`. Run `scripts/evaluate_full_sequence.py --checkpoint CHECKPOINT --source-run FRESH_OUTPUT/bonn_balloon --output FRESH_EVAL --device cuda:0` with the same CUDA/library environment for each stage, then run `scripts/summarize_fused_sequence.py` on the eight metrics in base/U/scheduler/both pre/post order. The existing `scripts/evaluate_run.py --run-dir FRESH_OUTPUT/bonn_balloon --output FRESH_TRACKING_JSON` computes the pose metrics. All outputs are in `Outputs/fused_reliability_20261029`; source recovery uses `provenance/tracked-changes.patch` and `provenance/task-files-delivery.tar.gz` there, without datasets, weights or binaries.

Verification: 27 focused CPU tests passed; live sparse/low-memory smoke completed; all four full live runs and eight evaluations completed; `git diff --check` passed. The 30-frame smoke failure is retained in `Outputs/fused_reliability_20261029-smoke.log` and the corresponding `smoke/` output. No commit or merge was made.



