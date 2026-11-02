# Flow4D Hybrid Tracking Implementation Plan

**Status:** All12 full training jobs,24 full native renders, primary collection and first independent V4 full audit passed. Whole-branch source reviewc31d413..0286c1a is performed (`APPROVED_WITH_MINOR`,0 Critical/0 Important/1 Minor); M1 reproduction masks are corrected in this docs-only wave. Final acceptance must satisfy the post-commit requirements below. Artifact root: [localization_hybrid_tracking_20261102](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Implement and fully validate per-input flow initialization and past-map RGB-D camera refinement above the accepted bootstrap+BA combination.

**Architecture:** Keep the existing complete linked worktree. First add a tracker-owned initializer for both persistent and scratch solves. Then add a typed one-way source-to-mapper per-input refinement protocol and distinct immutable refined output; use transported corrections only in mapper camera state.

**Tech Stack:** Python, PyTorch, existing DROID native BA/rasterizer/RAFT, dedicated flow-droid environment.

**Spec:** `docs/superpowers/specs/2026-11-02-flow4d-hybrid-tracking-design.md`

## Global Constraints

- Preserve U/affine/DINO, keyframe policy and local BA iterations. Loop closure, online global BA and final BA stay off. No map-to-DROID feedback.
- GMM, screen-radius pruning off, init1050/per-node50/automatic final4500 iso0, seed43, hybrid depth and accepted calibration remain fixed.
- Flow4D reference stays read-only. No final/future maps or GT in tracking.
- GPUs1,2,3, at most two owned tasks per card, subject to real free memory. No GPU0, no finite systemd service for worker admission.
- All new switches default disabled. Preserve old configs and immutable run evidence.

## Review Focus

1. Nonidentity rotations reveal left/right composition mistakes: Task1 tests an actual rotated source transform.
2. Rejected/dropped frames reuse scratch slots: Task1 tests per-input identity and both solve paths.
3. Mapper ACK precedes current work in old mode: Task2 tests typed ordering and disabled legacy order.
4. A map can contain future pose revisions despite old births: Task2 tests information horizon, not just Gaussian birth time.
5. Mapping inserts a frame later at a revised source pose: Task2 tests immutable causal pose plus transported active correction.

### Task 1: Per-input flow initialization

**Files:** Create `src/flow_droid/tracking/flow_initialization.py`; modify `src/motion_filter.py`, `src/tracker.py`, `src/trajectory_filler.py`, tracking enable predicates and causal provenance as needed; create `tests/test_flow_initialization.py`.

**Interfaces:** `FlowInitializer` owns immediately preceding input tensors and final tracked W2C. Its per-input proposal returns optional W2C plus JSON-safe attempt metadata. Proposal is applied before candidate append/local factors and as optional initial W2C before causal scratch factors. Observing the final pose advances previous-frame state. No prototype state in mapper snapshots.

- [x] Write failing CPU tests for actual composition with metric synthetic evidence, nonamplifying bounds, missing/degenerate depth fallback, every-input lifetime and scratch restoration/disabled parity. Record RED evidence.
- [x] Implement the minimal helper, reusing GeometryFrontend.pair_evidence with ordered input IDs and current measured sensor data. Follow exact bounds in spec; do not weaken existing RANSAC/support gates.
- [x] Wire one proposal per input to candidate and scratch paths; final source pose observes back into initializer. Log attempt, reference IDs, raw/applied motion, timing and cache/RAFT counters without tensors/NaN.
- [x] Run focused tests then complete CPU suite with CUDA hidden. Self-review and commit scoped files. Write report with actual test commands/results and limitations.

### Task 2: Per-input causal static-map tracking

**Files:** Create `src/flow_droid/mapping/causal_tracking.py`; modify `src/tracker.py`, `src/flow_droid/mapping/flow4d_mapper.py`, `flow4d_backend.py`, `u2d_runtime.py`, provenance and observability files as needed; create `tests/test_causal_map_tracking.py`.

**Interfaces:** `refine_frame` request contains immutable CPU pose/mask/frame data, handled before ordinary message indexing. ACK is typed `refine_frame_done`, with same frame ID and no pose_feedback field. Mapper tracks information horizon/version and writes `refined_trajectory.jsonl`/metadata. Refinement is before same-frame map revision/insertion. Transport saved left correction to delayed mapping source using existing source/active contract.

- [x] Write failing CPU tests for typed source/refine/map ordering, horizon violation, missing map/warmup fallback, map/optimizer invariance, one response per input, correction transport and disabled parity. Record RED evidence.
- [x] Implement bounded map-frozen RGB-D camera refinement using existing frozen-map/fixed-support helper, 15 formal iterations, no exposure optimization. Separate immutable causal source/refined from mutable mapper camera state.
- [x] Validate new options and incompatible combinations before launch. Keep source-only tracking journal/metrics independent; include per-input status, causal references, map horizon/version, latency and update evidence.
- [x] Run focused and complete CPU tests. Self-review and commit scoped files; report exact interfaces, tests, caveats and source hash scope.

### Task 3: Native gates, full matrix and independent evaluation

**Files:** Create `scripts/run_flow4d_hybrid_matrix.py`, `scripts/evaluate_flow4d_hybrid_matrix.py`, twelve scene-specific trial YAMLs under `configs/flow_droid/hybrid_tracking_20261102/`, focused harness tests and `docs/experiments/flow4d-hybrid-tracking-20261102.md`.

**Interfaces:** Four arms `accepted`, `flow_init`, `map_refine`, `combined` on full Sync332, Sync2358 and Box677. Reuse reliable process ownership/sealing/metrics primitives from existing matrix harness without rewriting old evidence or constants. Record every stage's real command/rc and own PGID.

- [x] Write harness tests for exact arm flags/budgets, memory/two-task admission, failure completeness, refined coverage and common-support intersections.
- [x] Create full config matrix and restart-aware controller with dry-run default, source/input/native/weight seals, fresh attempts, real worker exits and owned cleanup. Controller implementation and CPU validation complete; parent-owned formal launch must use a persistent tool session, never finite systemd admission.
- [x] Run full CPU suite and independent source review. Run native160/final20 gates for flow_init/map_refine/combined, verify actual activation, gradients and invariance, coverage/process closure. Fix defects before sealing formal source, retain all failed attempts.
- [x] Seal clean runtime and run all12 complete online+automatic4500 jobs. Admit a second task only if measured free memory covers the expected peak; pair training with evaluation if two training peaks do not fit. No edits to sealed runtime until all jobs exit.
- [x] Evaluate full source and online/refined trajectories separately. Run24 full renders: own_source and selected_online_mixed for ALL4 arms. Mixed controls use causal source on tracked frames; refined arms use selected refined output including source fallback; only untracked inputs use own offline fill. Save every pose origin and aggregate the same common NT IDs (complement of all4 training-node union). Keep mapper source/active node trajectories separate. Produce table, PNG/PDF, metrics CSV, latency/memory and activation/provenance receipts.
- [x] Independently reproduce all main metrics and validate all full stage exits. Actual V4 full audit returned0, errors empty;84 trajectory/480 reconstruction CSV rows reproduced. Report full evidence, negative outcomes and limitations.
- [x] Perform whole-branch source reviewc31d413..0286c1a: APPROVED_WITH_MINOR,0 Critical/0 Important/1 Minor; correct sole M1 by adding CUDA_VISIBLE_DEVICES=1 to all three accepted reproduction commands.
- [ ] Satisfy the post-commit scoped re-review, final-HEAD CPU collection/V5 audit, current state/memory, bundle/SDD archive and final reporting requirements in the authoritative final-acceptance receipt.

## Final acceptance receipts and post-commit requirements

- [x] Native160/final20 activation/gradient/strict-past gates and frozen-map invariance retained.
- [x] Formal3559 source/input/native/model seals retained; all12 train and24 render native workers actualrc0,0 live owned groups, original controller closed.
- [x] Reviewed814 same-path two-file collection-only compatibility integrated after closure; explicit immutable receipt SHA e6fb77238c2212651ade85a4b7375e99506cc2b49fde3ff3b2aa32d6a808b200; primarycollect rc0.
- [x] Full selected scene metrics/activation/work/Gaussian/resource outputs collected; common tracked262/259/618, actual1s pairs233/230/589, common four-arm NT145/162/299.
- [x] Exact clean814 CPU suite476 discovered,437pass39existing skips,rc0.
- [x] Original814 top-level/per-evaluation derived evidence snapshots preserved before later docs HEAD changes.
- [x] Independently certify full metrics/provenance: retained failedV3 exact-manifest gate; V4 exact three-journal enumeration correction passed [independent scoped review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/audit_manifest_fix_v4/independent_review_v4.json) and38 synthetic tests, preserving scientific code/tolerances and exact set/path/hash checks. [Actual V4 full audit](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/run_v4_20261102T095138_487225Z/audit.json) passed rc0 with340pins and no errors; [postflight](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/execution_v4_20261102T095131_736840Z/verification.json) confirmed clean unchanged814 and no scientific disagreements.
- [x] After the first independent pass and explicit authorization, integrate experiment/source-audit/plan documentation only; preserve raw and historical evidence. Current-state/memory/final archive updates remain part of final closure.
- [ ] Root completes final V5 preparation and recollect/re-audit at actual final docs HEAD with same receipt into new evidence directories; final completion.collection_head must equal actual HEAD.
- [x] [Whole-branch source review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/review.json) performed on c31d413..0286c1a; APPROVED_WITH_MINOR,0 Critical/0 Important/1 Minor (M1), JSONSHA `c5c27023eb23f3aebb63bf72d82299f53df462162bc265ee163ea00781174166`. M1 masks are corrected without changing logicalcuda:0 configs, runtime or tests.
- [ ] Obtain exactly one scoped re-review of this fix/bookkeeping commit; expected external record directory `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/scoped_rereview_v1/`.
- [ ] Require `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/source/final_acceptance.json` as authoritative actual final HEAD/CPU collection/V5 audit/bundle/SDD receipt. Bind completion.collection_head and final audit source state to that HEAD, verify final bundle+state/provenance and SDD archive/hash/cleanup, then final Chinese HTML reporting with all11 rulings/costs. Future gate execution/success must be read from actual receipts, not inferred from this checkbox plan.

The experiment's outcome supports keeping accepted bootstrap+BA default. Flow-only is mixed by scene; map selection worsens own-source ATE in all3, with common-NT reconstruction losses in both families. GMM/retention remain unchanged. Proposed U repair/source-prior/geometry-confidence/local-BA-factor/query-insertion followups remain unimplemented and unrun.

V4 audit SHA256: `be704e72427d9553bfd81dff52bba766f503784eb11725672ca0821d273652a4`; postflight SHA256: `ebbb9cc34bece4980740e3b4155cf573d503adfa5012411c95c7ccfd91b771f5`. Native GPU source remains3559; first collection/audit source814; subsequent docs-only HEAD retains the same365 runtime bytes.

Post-commit reconciliation is a requirement: preserve all original814/V4 and failed historical evidence; issue `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/source/final_acceptance.json` only from actual final receipts. No additional GPU trial or full-suite rerun is required for unchanged814 runtime/tests.
