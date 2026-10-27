# Online quality and efficiency implementation plan

> **For agentic workers:** Use superpowers:executing-plans in this existing feature checkout. Independent method switches, RED→GREEN tests and one final read-only review.

**Goal:** Test quality improvements under bounded compute/memory, including the user-requested efficient-SLAM memory practices and Fourier replacement of GMM.

**Architecture:** Preserve the shared Flow4D map and original DROID-W frontend. Small helpers under `src/flow_droid/mapping/` own optional temporal functions, bounded caches and sparse objectives; reference code has explicit hooks. No second pipeline, new network, renderer installation or frontend feedback.

**Tech Stack:** Existing flow-droid Python/PyTorch/CUDA/RAFT/rasterizer.

**Spec:** User-approved discussion immediately preceding implementation; constraints below are authoritative. Existing source/quality reports define the control.

## Global constraints

- Use branch `feature/u2d-flow4d` in place, baseline `a3c8ab9`; preserve user files, external GPU jobs and read-only references.
- Keep original DROID-W U/affine/DINO/local BA; no map feedback, loop/global BA or GT runtime poses.
- Do not reduce the reference budget silently. All changes are independently selectable; defaults remain reference pending evidence.
- Treat external efficient-4DGS-SLAM @70940c1 as read-only; record adapted sources/hashes. Fourier replaces opacity and rotation GMM only, retaining offsets and explicit birth gating. Fixed frame/nframes time origin; do not use moving sequence length.
- Preserve every temporal row and Adam moment through birth/clone/split/prune/empty maps and save/load. No silent row truncation. K=2 and K=3 are separate capacity/cost trials, not presumed compression.
- Preserve source dense-flow supervision as periodic correction; sparse validity checks use measured depth, candidate mask and forward/backward flow. Empty support produces finite zero.
- Bound GPU observation/flow caches, account resident bytes and transfers. Dynamic-only offsets and CPU RGB/flow archives already exist; do not claim them as new savings. Remove retained compatibility-camera GPU RGB duplication in memory mode.
- Online vs final refinement and train vs disjoint held-out metrics stay separate. Timing under external GPU contention is exploratory, not real-time acceptance.

## Review focus

1. Dynamic rows disappear or multiply after topology changes: check all temporal fields/moments and birth gates.
2. Occluded/wrong-flow correspondences: no invalid gradients or NaNs; full dense correction remains.
3. Cache eviction and history revisits: bounded bytes, identical values; no stale pair reuse.
4. View scheduling and time budget: coverage/fairness, full selected-frame logs, no omitted inputs disguised as throughput.
5. New checkpoints and legacy GMM checkpoints: explicit model identity, strict topology, matching render and optimizer binding.

## Tasks

### Task 1: Profiling and bounded memory

Files: `mapping/efficiency.py`, backend/camera adapter, renderer counters, `tests/test_mapping_efficiency.py`.

- [x] Test CPU LRU byte eviction/value identity; actual GPU cache hit/eviction and CPU camera image persistence.
- [x] Add optional bounded normalized-flow GPU cache, render call counters and per-node stage timings/memory. Cache keys include current/previous IDs and scale.
- [x] Record model/offset/Adam/camera/cache bytes separately; memory mode releases redundant mapper Camera GPU images after consumption.
- [x] RED→GREEN equal-update/lower transient CUDA allocation for graph release; preserve canonical means3D gradients when removing clones. Low-memory and cache-heavy trials are distinct.

### Task 2: Fourier temporal model

Files: `mapping/temporal.py`, reference Gaussian lifecycle/renderer, checkpoint adapter, `tests/test_temporal_fourier.py`.

- [x] Test zero-coefficient rotation, opacity/birth gating, finite gradients at zero rotation, fixed time and parameter counts.
- [x] Add `temporal_model: gmm|fourier`, `fourier_order: 2|3`; Fourier scalar opacity modulation and SO(3) residual with zero coefficients and opacity bias8; separately test bias.4 after diagnosing saturation.
- [x] Test actual CUDA birth/clone/split/empty prune and named Adam save/load; compare rendered checkpoint images.
- [x] Keep GMM source behavior and old checkpoint loading intact; reject temporal-family/capacity relabelling; document port differences.

### Task 3: Hybrid sparse/dense dynamic supervision

Files: `mapping/efficiency.py`, reference mapping flow sites, `tests/test_mapping_efficiency.py`.

- [x] Test analytical pixel motion/sign/offset gradients, occlusion, nonfinite rejected matches and empty support; exclude unborn rows at previous time.
- [x] Add `sparse_flow` with at most2048 dynamic centers, bidirectional projection residuals, source/target measured-depth visibility and FB checking. Dense iteration every4 eligible iterations; original default stays dense.
- [x] Add symmetric sparse loss at window/history/refinement sites without touching RGB-D supervision; count dense/sparse calls and valid support.

### Task 4: Birth, geometry and local rigidity

Files: `mapping/efficiency.py`, backend insertion/reference birth hook, mapping loss hook, tests.

- [x] Independently test coverage/depth-consistent deduplication; pixel-footprint scale initialization; sparse reliable RGB-D point-to-plane regularization; cached dynamic edge-length regularization.
- [x] Reuse insertion render; no extra full-frame render per optimization step. Refresh capped graph at node/topology changes, filter color-disagreeing neighbors; historical objectives exclude unborn points/edges.
- [x] Preserve zero-flag path and all sampled attributes; plane/edge/rotation/depth-edge analytical regressions RED→GREEN.

### Task 5: Budget scheduling and contribution filtering

Files: efficiency helpers/reference mapping hooks/configs/tests.

- [x] Add opt-in rotating view/history limits and separate soft wall-time cap; explicit minimum iteration count and completed-budget logs.
- [x] Low-frequency visible-center error statistics gate densification; unknown/occluded rows protected. Not a FastGS footprint reproduction; no new deletion policy.
- [x] Test view coverage, dynamic/dense budget completion and topology alignment. Corrected loss compensation's effect on densification statistics; rerun normalized views separately from prototype.

### Task 6: Independent trials and final review

- [x] All28 pilot processes/evaluations complete. Independent fixed-pose/U/RGB-D comparisons, plus repeat/prototype-correction/combination controls. Basis families start from fresh initialization. All pilots compare before refinement (refine0); previous final-refinement evidence is separate, not rerun or claimed here.
- [x] Report PSNR/SSIM, both depth conventions/coverage, actual camera ATE/RPE, render/flow/transfer counts, timings and resident/peak memory; record shared-GPU contention.
- [x] Spend saved view budget on90 steps versus control50; observed map time remains below control. This is not exact wall-clock stopping. Reject contribution/plane/rigidity/time truncation; keep Fourier optional after quality loss. No end-to-end real-time claim.
- [x] Fresh read-only review and regressions;125 tests and activation pass. Source audit/report complete. Workspace source lock/bundle updated after evidence commit.
- [ ] Longer/multiple-seed live real-time and independent surface/dynamic-object acceptance remain pending. Fast balloon intermediate-frame mismatch is retained in qualitative evidence.

## Execution ledger

- Ruling: user authorized all trials and explicitly added memory/Fourier; implement in existing feature checkout without additional approval prompts. Keep old defaults as the experimental control.
- Ruling: original efficient model includes silent temporal-row mismatch fallbacks; port strict contracts instead. Existing source already uses dynamic-only offsets and CPU RGB/flow, so measure only additional savings.
- First12 arms completed; extra calibration/memory/repeat/view-correction controls and candidates run separately. Do not reinterpret early source hashes as final-code execution.
- Ruling: sparse flow reduces flow render count about76% but not total observed time. View scheduling halves RGB-D render count and is the leading candidate; combine only neutral/beneficial resource/growth options. Test90 iterations with reduced view cost against the original50 at observed wall budget. Fourier remains experimental if it loses quality.
- Final selection: normalized views + low-memory mode,90 map iterations/node. Contribution center proxy rejected after birth/touched eligibility correction; selected profiles omit it. Fourier90 remains lower validation RGB and worse expected depth than GMM90. Default reference remains unchanged.
