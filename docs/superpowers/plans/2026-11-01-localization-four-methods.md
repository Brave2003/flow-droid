# Four localization methods implementation plan

> **For agentic workers:** Use superpowers:executing-plans for the assigned
> isolated component; parallel workers have disjoint file ownership.

**Goal:** Implement all four candidates and finish18 full matched localization
and reconstruction experiments before summarizing every result.

**Architecture:** One complete source with default-off method switches. Tracking
geometry evidence affects DROID only through explicit initialization/weights;
mapper maintains independent active cameras. One controller owns GPU admission,
processes, run evidence and all-frame evaluations.

**Tech Stack:** flow-droid Python/PyTorch/OpenCV, existing RAFT and DROID CUDA,
existing Flow4D rasterizer and automatic final_refine.

**Spec:** ../specs/2026-11-01-localization-four-methods-design.md

## Global constraints

- GPUs1,2,3 only; at most two owned jobs per GPU; actual free memory gates starts.
- Dedicated `/home/zhaoyong/miniconda3/envs/flow-droid/bin/python` environment.
- No GT in initialization, weights, masks, pose corrections or run decisions.
- Keep GMM, sufficient Gaussian retention, loop/global/final BA disabled.
- Keep frontend source and mapper active poses separate; no tracker feedback.
- Complete three scenes times six arms, full support, automatic final4500.
- Preserve old outputs and real failures; one sealed code source per formal batch.

## Review focus

- World-to-camera transform composition and RAFT flow direction must be tested.
- Invalid/occluded depth must not become false dynamic evidence or NaN weights.
- Keyframe removal must not corrupt timestamp-keyed caches or disconnect graphs.
- Mapper geometry must have real camera gradients and frozen Gaussian/Adam state.
- Supervisors must distinguish live, failed, interrupted and completed jobs.

## Tasks

- [x] 1. Pin clean baseline; run dedicated CPU suite and preserve its log.
- [x] 2. Implement/test robust RGB-D motion and BA evidence in tracking modules.
  Inputs: CHW RGB, HW measured depth, fx/fy/cx/cy, dense forward/backward flow.
  Return SE3 source-to-target and reliable static confidence, plus support stats.
  Verify synthetic camera motion with moving foreground, inverse direction,
  missing depth, no support, coverage and disabled identity behavior.
- [x] 3. Implement/test bounded static geometric pose-window optimization and
  backend hook; retain source/active separation, frozen map and first anchor.
  Verify synthetic multiview convergence, rejected invalid steps, unchanged map.
- [x] 4. Root integrates evidence before initial BA and into local BA weight
  input; adds measured sensor depth ownership and timestamp-keyed cache.
- [x] 5. Root implements/tests information-based keyframe selection and retention
  with forced candidate fallback and connectivity protection.
- [x] 6. Build/test resumable18-arm controller, immutable per-run config/source
  seals, owned process groups, memory-aware GPU admission and result collection.
- [x] 7. Independent review, complete CPU suite, native integration smokes; seal
  the runtime source only after mechanism activation and pose gradients are shown.
- [x] 8. Execute all18 full runs, automatic4500 refine and all-frame evaluations;
  use fresh retry directories for fixes, retain failures and actual exit codes.
- [x] 9. Verify every expected run/artifact/metric scope, make full result table
  and report methods' gains, regressions, timings and remaining limitations.

## Execution ledger

2026-11-01: user explicitly authorized all four approaches, GPU1/2/3 two slots
each, final per-experiment summary after completion. Runtime branch created
from8ed1dad in the existing isolated worktree; original branch remains pinned.

Implementation and independent CPU review are complete. Native smoke and full
quality results remain pending; final source sealing follows the native gate.

2026-11-01 final ledger: all18 full online runs,36 all-frame renders and3
future-map pose exports succeeded at sealed4689610. Six separately scoped
active-camera render supplements also succeeded. All63 latest workers have
real rc0 and exited process groups; nine historical interruptions remain in
the immutable evidence. The independent18-run/75-scope pose audit and final
configuration, iteration-journal and provenance checks passed. The native
GT-v2 evaluation-only compatibility patch was integrated after all63 jobs;
the complete CPU suite ran399 tests (360 passed,39 environment skips).
See docs/experiments/localization-four-20261101.md for final tables, scope
boundaries, artifact paths and candidate decisions. No method is promoted
to the default on the basis of this single-seed three-scene comparison.
Evidence is retained under review_artifacts/localization_four_20261101 and the
external artifact root declared in docs/experiments/localization-four-20261101.md.
