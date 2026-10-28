# Geometry and budgeted Gaussian allocation — pending implementation

**Status:** Analysis/design only. User requested no runs. No training, tests,
profiling, compilation or new dependency installation is authorized by this plan
until the user resumes runtime work. Online SSIM is excluded from the active
method; preserve its historical experiments. Source base:5021c5a.

**Goal:** Improve reconstruction geometry/detail at a recorded compute budget,
preserving clean DROID-W localization and Flow4D dynamic reconstruction.

## Fixed boundaries

- Original frontend U/affine/DINO/local BA, no map feedback, loop/global BA or
  GT runtime poses. Single flow-droid environment and shared static/dynamic map.
- Online DSSIM0. Preserve source final-refinement L1/DSSIM; the user rejected
  online SSIM, not the existing Flow4D refinement objective.
- Keep current memory optimization and Fourier option. Use GMM controls first;
  do not mix a time-model replacement into geometry/allocation attribution.
- Preserve original code/reference repositories, user files and renderer API.
  Create implementation files only when needed; no placeholder architecture.
- Future runtime: physical GPUs2/3 only, inspect existing and projected occupancy,
  retain50% aggregate card monitoring. Current pause overrides all run commands.

## What the current code actually does

- `flow4d_backend.py::_insert` already uses RGB-D lifting, motion/flow insertion,
  depth-hole filling, original sampling and nearest-neighbor scales. Simply
  adding depth backprojection would duplicate an existing function.
- `reference/gaussian_model.py` initializes zero normals, equal-axis scales and
  identity birth quaternions. Dynamic GMM rotations separately start near
  identity and override the canonical quaternion when rendered.
- `map_geometry.py::depth_surface` already supplies depth-edge-filtered world
  normals; existing plane regularization is a different, previously weak trial.
- `efficiency.py::ContributionFilter` scores centers. Its corrected trial lost
  quality; it is not the complete FastGS footprint method.
- Existing selective insertion only suppresses redundant candidate pixels.
  It does not select a bounded set of missing/high-error surface locations.
- Warmup/5-keyframe delay and missing right-bracket/tail handling remain. Geometry
  changes cannot recover a motion observation the scheduler never supplies.

## Method sources and adaptation limits

- [EDGS official implementation](https://github.com/CompVis/EDGS): dense matched
  image correspondences improve initialization. Here measured RGB-D already
  supplies dense positions; borrow the initialization emphasis without adding
  RoMa/triangulation. Normal-oriented covariance below is our proposed extension,
  not an EDGS reproduction.
- [ConeGS project](https://baranowskibrt.github.io/conegs/): error-guided pixel-cone
  insertion using an iNGP depth proxy and primitive budgets. Proposed RGB-D
  adaptation uses reliable measured depth and dynamic error attribution;
  no extra iNGP model or claimed paper-equivalent performance.
- [FastGS project](https://fastgs.github.io/): multi-view high-error pixel counts
  within Gaussian footprints drive growth/pruning. Implementing another center
  score would repeat the rejected proxy. Exact footprint scoring is a later,
  larger change with explicit renderer compatibility requirements.
- [RaDe-GS project](https://baowenz.github.io/radegs/): useful reference for depth/
  normal-aware geometry, but replacing the renderer is outside the first phase.

## Phase 0 — isolate avoidable overhead

Files: `reference/mapping.py`, existing resource tests and source audit.

- [ ] Audit the mask-render `.cpu().numpy()` in mapping and refinement. The
  mapping copy feeds debug plots and must be gated with its actual visualization
  consumers; the refinement copy appears unused. Preserve tensor mask loss.
- [ ] Move repeated directory creation out of iteration/view loops where safe.
  Preserve explicit image exports and per-frame journals.
- [ ] Once runtime is resumed, prove same-start losses/gradients/updates and debug
  export behavior; measure synchronization/transfer/wall cost. No guessed speedup.

## Phase 1 — reliable surface-oriented birth (first new quality mechanism)

Files: extend `mapping/map_geometry.py`, thin insertion hook in
`mapping/flow4d_backend.py`; Gaussian lifecycle hook only if dynamic orientation
is subsequently enabled. Future tests: `tests/test_surface_birth.py`.

- [ ] First target reliable background Gaussians **inside the existing joint
  mapper**. Keep dynamic birth/fitting unchanged; do not split reconstruction
  into a static-only run followed by a separate dynamic system.
- [ ] Use original measured `camera.depth` for normal confidence, not motion-NN
  filled depth. Reject holes, discontinuities, nonfinite/degenerate and uncertain
  normals. Such points retain the existing birth initialization.
- [ ] Reuse birth positions, colors, sample count, opacity and tangent scale from
  the control. Align local z with world normal; initialize smaller normal-axis
  thickness. No new learned normal parameter or per-iteration normal network.
- [ ] Keep projected footprint/condition number bounded; conservative fallback
  for unreliable/grazing regions. Cache only at node/revision boundaries.
- [ ] Separate regularizer and initializer effects: A=current birth/map isotropy10;
  B=current birth/map isotropy1; C=surface birth/map isotropy1. Same refinement
  settings across arms. If B harms dynamic quality, stop and redesign the shape
  regularizer before combining effects. Uniform sphere pressure must not silently
  undo the initializer.
- [ ] Test known planes/rotations, quaternion convention, measured-vs-filled
  support, zero/one/three points, finite scales and unchanged fallback/default.
- [ ] Dynamic extension is a separate gate: GMM control quaternions must inherit
  the new orientation (canonical `_rotation` alone is insufficient); Fourier
  zero residual must preserve it. Verify clone/split/prune/Adam/checkpoint and
  active/historical covariances before enabling anisotropic dynamic births.

## Phase 2 — error-attributed directed insertion (ConeGS-inspired)

Files: focused `mapping/birth_allocation.py` when implementation starts;
existing insertion/render hooks; future `tests/test_birth_allocation.py`.

- [ ] Reuse current observed-stage RGB, depth and coverage renders at a growth
  event, not an additional dense render every optimization iteration.
- [ ] Distinguish actions: low coverage + reliable measured depth → birth;
  covered but consistent motion residual → motion update; persistent trusted
  compensated detail error → capacity; occlusion/invalid depth/inconsistent
  correspondence/pose uncertainty → defer. High U alone is not proof of motion
  or missing geometry. Keep known occluded Gaussians.
- [ ] Select at most a fixed spatially stratified pixel budget. Use measured-depth
  cone placement and explicit birth-source provenance. Inferred filled pixels
  must not masquerade as trusted geometric evidence.
- [ ] Perform dynamic deduplication at the current deformed position, with birth/
  visibility checks. Avoid deleting a moving object because its old location is
  empty, or inserting it repeatedly at every new position.
- [ ] Compare against original insertion and the previous selective-birth flag
  separately. Reuse existing complete Gaussian/temporal/optimizer insertion
  lifecycle; do not maintain a parallel map or manually truncate row arrays.

## Phase 3 — footprint-based growth/pruning (FastGS-inspired)

- [ ] First document exactly which footprint pixels are counted and how touched,
  visible, born and occluded support is distinguished. A rectangle/center proxy
  is an approximation, not the original method.
- [ ] Accumulate bounded multi-view statistics at each frame's deformed position;
  invalidate on topology/pose revisions, protect new/unknown/occluded rows.
- [ ] Stage observation-only scores before enabling growth, then growth before
  pruning. Unseen/low-contribution-in-current-window is not deletion evidence.
- [ ] If exact scoring needs native instrumentation, use a separately reviewed
  patch preserving forward RGB/depth/opacity/touched, pose/offset gradients and
  flow interfaces. Do not overwrite dirty thirdparty work or install competing
  same-named rasterizers. No native build during the current runtime pause.

## Independent motion-scheduling follow-up

- [ ] Add observations when the camera stops making keyframes; reuse private
  past-reference native solves, explicit pose-quality gating and ordered events.
  This requires a separate protocol/queue test plan, not a hidden birth-policy
  side effect. Record availability, tail coverage, map age and failed poses.
- [ ] Then consider motion-triggered node selection instead of fixed stride3,
  keeping required observations and bounding extra pose/RAFT work.

## Acceptance and execution order

Execute Phase0, then Phase1 A/B/C. Only a supported quality/cost change becomes
the control for Phase2. Phase3 and scheduling remain separate experiments.

- [ ] Repeated seeds and current baseline before new claims; preserve raw/full/
  masked RGB, SSIM, raw/expected depth **and coverage**. Neither depth convention
  alone establishes geometric improvement. Add independent surfaces when available.
- [ ] Motion-region quality, start/stop/occlusion recovery and historical frames
  must not degrade for a background-only improvement; U candidates are not GT labels.
- [ ] Hold out the union of every arm's training nodes, including139; no evaluator
  fitting. Record actual camera ATE/RPE, estimator provenance and failure coverage.
- [ ] Compare equal update budget and equal wall-time budget, not only per-node
  iteration labels. Include scoring/normals/RAFT/copies/peak memory, Gaussian count
  and screen footprint cost. No guessed realtime or paper speed multipliers.
- [ ] Keep every old result immutable. Add an implementation plan/RED→GREEN checks
  at each phase; no algorithm change is implemented or validated by this document.
