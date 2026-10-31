# Fused reliability 2×2 validation — 2026-10-29

Completed: all four live runs, inline refinements and eight all439 evaluations
finished. The 269-frame common nontraining comparison, interaction, support,
provenance and limitations are recorded in
`docs/experiments/fused-reliability-2x2-2026-10-29.md`. The isolated changes
remain unmerged; no default promotion is established by this single-seed run.

Four fresh live runs compare GMM controls with U motion evidence and causal dynamic-view scheduling, individually and together. The common tracking prior selects registered sensor depth passing the local continuity gate and falls back to focal-corrected Metric3D where needed; invalid predictions remain missing. This is hard-gated selection, not continuous confidence weighting.

All arms use Bonn balloon 439 inputs, seed and sampling seed 43, original frontend U/affine/DINO and local BA, no loop/global BA or map feedback, stride-three delayed observations, isotropy 1, sparse flow and low-memory mode. Mapping uses 1,050 initialization and 50 subsequent steps, a 3/1 view/history policy, and own-map 1,500-step refinement with view limit 0. There is no online DSSIM or targeted surface birth. CUDA device is internal 0, physical GPU 3.

The scheduler collects detached bidirectional evidence only from existing dense renders during iterations 25–33; sparse-flow cadence leaves iterations 28 and 32. At 34 it freezes scores and can replace at most one non-newest slot through 49, preserving predecessor/cache class. It falls back without support. U evidence alters the effective dynamic mask consumed by this scheduler in the combined arm. Report support, replacements, host enqueue/selection timing, work and memory; host enqueue time is not GPU scoring time.

Acceptance requires focused regressions, a live short smoke, and all four fresh runs with all439 pre/post evaluations. The primary RGB metric is Flow4DGS-compatible `RGB>0 AND depth>0` PSNR (`psnr_observed`); raw rendered RGB, SSIM/LPIPS, raw and expected depth, opacity mean and coverage, own-pose SE(3) ATE/RPE without scale fitting, and the complement of the actual union of all four training sets are reported alongside it. Full-image PSNR remains an optional boundary diagnostic and does not enter method selection or conclusions. Validate 439 unique frames and the checkpoint time horizon. Preserve source/config/input/checkpoint hashes, node lists, work counters, timings, memory and failures. Formal conclusions use all439 only; short runs are diagnostic.

Scheme 1 Fourier and scheme 2 U were previously tested independently; scheme 3 scheduler and scheme 4 targeted birth were also independent trials. Their full439 reports show mixed pre/post tradeoffs, not a demonstrated fused gain. Earlier sensor gains used an older learned focal baseline; short 140-frame sensor reconstruction and isotropy forks are diagnostic. The focal correction, scale/isotropy changes and this unvalidated interaction must not be added as independent improvements. Heterogeneous work or hardware cannot establish equal-cost speedup.

## 2026-10-29: map-feedback/global-BA follow-up

An opt-in U+scheduler candidate with deferred refinement, metric-depth-preserving
final global BA, and no tracker feedback completed all 439 inputs. Its strict
source-trajectory result is recorded in
`docs/experiments/global-ba-map-feedback-2026-10-29.md`. It is a candidate only:
valid RGB-D PSNR improves over the earlier U+scheduler arm, while expected-depth
error and keyframe translation RPE worsen. The old 53 mm trajectory text and the
strict 26 mm SE(3) result are different evaluators and are not compared as a BA
gain.

An exact no-BA twin completed with the same U/scheduler, deferred-refinement,
metric-depth, 1,500-step, seed, node and work settings; only `final_ba` and
`allow_ba` are disabled. It is the causal comparison for final BA. It reports
32.3584 dB valid PSNR versus 32.2765 dB with BA, while strict keyframe ATE is
26.510 versus 26.872 mm and translation RPE is 18.547 versus 20.914 mm.
Final BA is therefore not promoted for this arm.

## 2026-10-29: non-keyframe refinement ablation

The refinement implementation samples all saved mapping viewpoints, including
delayed additional observations. A fixed-map stride-two ablation isolated this
behavior using the same 243-node checkpoint and 1,500-step budget. The all-node
fork (53 keyframes plus 190 delayed nodes) reaches 32.4674 dB valid PSNR and
28.4980 dB full-image PSNR on all439; the keyframe-only fork reaches 29.4587
and 26.6851 dB. On the 196 common nontraining frames, the all-node fork is
2.2686 dB valid PSNR above keyframe-only. Expected-depth error is 7.162 mm
lower on all439 and 6.691 mm lower on common nontraining frames.

This is a causal refinement-view result, not a mapping-node comparison. It
requires retaining delayed non-keyframes in the refinement pool. Full details,
work counters and artifact paths are in
`docs/experiments/nonkeyframe-refine-stride2-2026-10-29.md`.

