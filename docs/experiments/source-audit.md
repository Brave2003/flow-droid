# Source / compatibility audit

## 2026-10-27: bounded mapping and Fourier port

Opt-in experiments now cover cache/resource accounting, efficient-SLAM memory
practices, Fourier opacity/SO(3), hybrid flow, birth/geometry/rigidity, view/time
budgets and contribution gating. Original GMM/DROID defaults remain controls.
The read-only efficient source is70940c1; exact adapted files/hashes and deviations
are in `reference/SOURCE.md`. No renderer installation or frontend edit.

Unlike the old memory patch's detached canonical flow means, this port preserves
the reference means3D gradient. CUDA same-map tests verify equal updates and
lower transient allocation with graph release. GPU caches are bounded, separate
tradeoffs; a cache-heavy profile can increase peak memory. No historical-offset
offloading or bounded nodes×dynamic-rows storage is claimed.

Fresh review identified birth-eligibility leaks in plane/rigidity objectives,
NaN gradients on rejected sparse matches, and shortened hybrid calls without
dense correction. Four CPU regressions reproduced the findings before fixes.
Subsequent calibrated Fourier initialization and low-memory port have targeted
CPU/CUDA tests. View-loss compensation initially inflated density statistics;
a separate RED→GREEN regression now removes that scale from statistics while
preserving optimizer gradients. Early prototype runs retain their original
metrics/source hashes and are labelled separately, not silently rewritten.

See `online-efficiency-2026-10-27.md` for the matrix, shared-GPU limitations and
pending full-sequence/causal/independent-surface acceptance.

## 2026-10-27: opt-in mapping quality experiments

These are method experiments, not source-compatibility patches. Defaults retain
the Flow4D loss, exposure optimizer and weight10 isotropy. Optional local birth
sampling, persistent exposure, consistent exposure refinement, weight1 isotropy
and conditional expected-depth supervision are documented in the reference
`SOURCE.md`. The last option needs a differentiable white-RGB coverage pass
because the pinned native extension ignores opacity-output gradients; no native
package or frontend was changed. Optical-flow supervision remains original.

Evaluation distinguishes the actual trained image model from stale exposure
values after raw-RGB refinement. Held-out input frames use interpolated map
offsets/exposure and fixed offline-filled camera poses, without fitting. A saved
map loader restores named optimizer groups/moments for controlled refinement
forks; it rejects unknown image-formation stages and relabelling refined maps.
This is not SLAM resume. See `map-quality-2026-10-27.md` for retained evidence,
invalid-gradient trial exclusions and current non-acceptance of new defaults.

## 2026-10-27: original shared Flow4D backend

Reference: `Flow4DGS-SLAM @ ecb4e94c4a3dc3b06430bfb73c528393b3403178`.
The namespaced source copy, original file hashes, method extraction and exact
compatibility patches are recorded in
[`src/flow_droid/mapping/reference/SOURCE.md`](../../src/flow_droid/mapping/reference/SOURCE.md).

Compatibility changes are distinct from method experiments: relative imports,
offset-only dependency loading, actual-size pixel grids, CPU/GPU input boundary,
finite singleton neighbor scale and empty dynamic survivor handling. The model,
renderer, initialization, mapping, refinement, motion initialization and
insertion arithmetic otherwise come from that pinned reference.

User-authorized method boundary: DROID-W owns poses/2D U, U replaces semantic
motion masks, both map classes use measured RGB-D, backend pose optimization
is disabled and source exposure remains optimized. All static and dynamic map
parameters are optimized together. Original GMM is the reference for later
Fourier/memory ablations. Do not merge the older frozen native-static prototype
into this backend or call its results a reproduction of the shared-map method.

## RGB-D prior experiment — 2026-10-27

Opt-in `tracking.depth_prior: sensor` forwards reader-associated metric depth
through Tracker → MotionFilter → existing DepthVideo prior buffers. Invalid
depth is zero (unconstrained); no GT, YOLO or map-to-tracker feedback is used.
The original DINO/affine/uncertainty model, factor graph and CUDA BA are intact.
Default remains the original learned prior. The monocular network is not
constructed in sensor mode. Native mapping is excluded from this experiment
because it expects saved monocular priors; use tracker-only or Flow4D backend.
Changing prior type is an algorithm experiment, not a compatibility patch.
In sensor mode only, registered depth receives RGB's full-resolution geometric
undistortion with nearest sampling and zero borders before existing resize/crop.
This corrects the old reader's RGB-only rectification for this RGB-D experiment;
the same rectified depth is consumed by its frontend and Flow4D backend.
First exploratory unrectified sensor runs are superseded for acceptance.

## Causal pose / reliable depth experiment — 2026-10-27

`tracking.causal_tracking` adds per-input pose estimation through the existing
filler and MotionFilter features, not a second frontend. It uses two past
keyframes, a temporary slot, motion-only BA and original source uncertainty.
Valid measured source depth is used in sensor mode with estimated fallback;
all source/scratch state is restored. `FactorGraph.update(upsample=True)` gains
an optional postprocessing flag; causal solves set it false to prevent source
depth writeback. Default/keyframe/offline solver and uncertainty behavior stay
unchanged. Global BA/loop remain disabled and map reads original keyframes only.

`sensor_depth_filter: edges` gates frontend prior support by local hole/depth
spread only; backend RGB-D and original motion mask remain unchanged. Journals
and provenance live in observability, solver helpers in tracking, evaluation in
evaluation. Failed single-reference/PnP variants are not live production modes.

## 2026-10-28 mapping/evaluation compatibility notes

Checkpoints now persist render background (real CUDA roundtrip regression);
legacy archives without the field keep black. `get_dataset` accepts a
mapping-only measured-depth rectification override. The default and all
frontend call sites remain unchanged; the override does not select a different
tracking prior. Common held-out evaluation accepts explicit input IDs and
exported actual cameras, rejects training overlap/missing cameras and records
reference depth geometry. These are separate from optional online DSSIM and
offline denser observation experiments. See `joint-target-2026-10-28.md`.

## 2026-10-28: delayed live map-time observations

Opt-in publisher synchronization and a compact owned DepthVideo snapshot avoid
cross-process scratch writes. New public filler helper requires an owned
snapshot; its optional upsampling suppression leaves existing filler/causal
defaults unchanged. No native DROID uncertainty/affine/BA policy is replaced.
Historical extra cameras use absolute endpoint corrections; new journal code
belongs in observability. This is separate from source arithmetic compatibility
and keeps the original Flow4D optimizer/representation. Runtime provenance now
also hashes observation/snapshot/journal helpers. See `delayed-online-2026-10-28.md`.

## 2026-10-29: metric-depth provenance and opt-in pose studies

The corrected Metric3D focal/depth-prior implementation is part of the input
contract for the fused reliability experiments. Runtime checkpoint provenance
therefore hashes `src/utils/mono_priors/metric_depth_estimators.py` alongside
the mapper, tracking and observation helpers. This records the source used to
produce a checkpoint; it does not relabel an older checkpoint or promote the
correction independently of the matched full439 evidence.

Map-camera pose windows, deferred refinement, map-to-frontend feedback and
final/global BA are opt-in experiment mechanisms. The project default remains
one-way frontend-to-map pose consumption until an exact full439 no-BA twin
isolates the final-BA effect. Strict trajectory comparisons use the retained
source/frontend poses with SE(3) alignment and no scale fitting; legacy
`metrics_kf_traj.txt` output is diagnostic only.

## 2026-10-31: unified final-refinement lifecycle

The actual dirty October 30 suite source is preserved as `7f7572f`, including
the previously untracked runtime imports, configs and historical tools.
`execution-baseline-20261030.md` and its inventories separate that source
snapshot from the different source hashes recorded by historical checkpoints.

The lifecycle integration calls `Flow4DMapper.final_refine()` once from
termination on the same online backend and Adam state. Phase-specific final
isotropy and RNG settings retain the 4500/iso0 recipe while preserving online
isotropy 1. It does not change the original reference loss, renderer, GMM,
frontend producer or local BA. The old external queue/generator entry points
are retired. Verification and CUDA limitations are recorded in
`automatic-final-refine-20261031.md`.

Separately, the optional GUI import now occurs only in the GUI-enabled
branch. Previously importing `SLAM` with CUDA hidden imported the OpenGL
sorter, which immediately raised `ImportError`; moving this import permits
real CPU termination/entrypoint checks without changing rendering or SLAM
algorithms. No dependency installation or shared-environment change was made.

## 2026-10-31: post-matrix compatibility and resource supervision

The completed four-arm matrix and its 96 native render passes stay pinned to
`3f8799f`. The changes below are integrated only after all those jobs exit;
their results are not relabeled with a later runtime commit.

- `eval_traj.py`: installed evo 1.11 `align_trajectory` returns a new aligned
  trajectory. The old compatibility fallback discarded it, so native APE used
  unaligned positions despite printing fitted Sim(3) parameters. Both callers
  now consume the aligned trajectory. Public return shapes and intentional
  `correct_scale=True` stay unchanged; the independent SE(3)/scale-one evaluator
  is untouched. Eight real-evo CPU regressions pass. The older in-place API
  branch is reviewed but not exercised against a second installed evo version.
- `Flow4DMapper`: under the existing `memory_efficient` option, synchronize and
  release unused CUDA allocator blocks at finished mapper boundaries. Clear
  the owned snapshot after the ready batch, before blocking on the next recv.
  Five CPU contracts exercise actual mapper methods and real weak references,
  Pipe, tensors, gradients, Adam and RNG. CUDA API mocks verify calls only;
  a separate native allocator check is required. No math, frontend policy,
  live parameter or observation/ACK ordering is changed. Wall-clock scheduling
  can differ, so this is not a claim of bitwise whole-SLAM equivalence.
- `run_temporal_pose_matrix.py`: training admission now requires 18000MiB;
  evaluation/gradient admission requires 9500MiB. Selection/spawn/registry are
  serialized; startup cooldown and completed-tracking evidence prevent two
  heavy initializers sharing a card. Only authorized GPUs2/3, maximum two owned
  jobs each, are considered. Independent full/eval failures clean only the
  failed owned process group and produce partial_failed; smoke or source-pin
  failure invalidates the matrix. Source pins are checked through final stage
  completion, including child-group drain. Nineteen CPU regressions include
  actual separate process sessions and fake resource readings; they do not
  establish GPU memory safety for every sequence. The runtime watcher covers
  tracked execution Python/YAML and HEAD; external renderer binaries and
  weights need their separately recorded provenance and are not watched.

Dedicated-environment CPU suite after integration: 281 tests, OK, skipped39
(native CUDA); `/tmp/flow-droid-unified-final-cpu-20261031.log`.
No shared-environment package or renderer binary was replaced. This patch
does not implement dynamic support lifecycle or final-refinement scale bounds.


## 2026-11-01: GMM visibility experiments, isolated complete source

The accepted restored source remains `270cccddc0311befaf0ddb86dbe473f1d390f438`.
The complete development branch `work/visibility-gmm-full-20261101` combines the
optional bidirectional mapping evidence (`73017ee`, missing-flow reset `58c9246`)
and optional offline deformation prior (`59c5e21`). All new mechanisms are off by
default. The frontend U model, BA policy and one-way pose interface are unchanged.
This is an isolated worktree; the dirty main checkout and protected P0 are not reset.

The three full fresh-online flow experiments run from their immutable complete
`58c9246` tree, each 358 input frames followed automatically by 4500 final-refine
steps. They are not relabeled with later integration commits. The dedicated
flow-droid environment uses the original `a77f892a...` native rasterizer; no shared
package or binary is replaced. GPU1/2/3 each run one fresh-online job. Source and
native origins are audited in every child; pending/failed steps do not count as
completed experiments.

The independent opacity-only route is implemented and reviewed separately before
integration here. Its new checkpoint must not be silently read with an older
renderer that ignores independent opacity means/scales. The historical 5270319
fragment experiment already ran a full 4500-step matched pair and did not remove
the ghost; new tests must distinguish new negative evidence from that failure.

See `docs/superpowers/plans/2026-11-01-gmm-visibility-full.md` and its external
immutable run evidence. No result is called a fix based on source PSNR alone.

## 2026-11-01: four localization mechanisms, prospective matched matrix

The user retired the fixed novel-view ghost investigation. Historical evidence
above is preserved; no new ghost suppression or Gaussian deletion experiment is
part of this matrix. GMM and restored Gaussian retention are held fixed.

Algorithm switches are default-off and separate: measured RGB-D/RAFT bootstrap
before first BA, independent geometric conflict calibration of BA input weights,
static 3D mapper camera window, and static-motion keyframe/edge selection. The
source U/affine/DINO objectives are unchanged. Mapper active cameras never feed
back into the tracker. A separate final-map pose-only pass is labeled offline.

Compatibility changes are bookkeeping only: snapshot helpers are bound to the
actual snapshot object and measured-depth timestamp set; legacy CPU video mocks
without cfg retain the disabled behavior; an initially empty Gaussian tensor is
normalized to empty Nx3 for geometry fallback; CPU checkpoint readers pass str
paths for the installed PyTorch mmap API. None replaces a renderer or package.

The dedicated flow-droid environment, native module hashes and weight hashes
are sealed before execution. GPU1/2/3 are permitted with two owned jobs maximum
per card; GPU0 is excluded. Prospective design, 18 full fresh-online configs,
strict full-frame/automatic final4500 validation and evaluation conventions are
documented in docs/experiments/localization-four-20261101.md. No quality gain is
inferred from CPU tests or short smoke sequences.

The first five native gates at b1d55e3 all completed with real rc0: three
160-frame online/final20 arms, full-frame LPIPS evaluation and full-frame
frozen-map camera optimization. BA evidence exposed repeated computation with
the initial128-pair LRU. The subsequent performance-only patch retains512 CPU
timestamp-keyed evidence entries and logs actual cache/RAFT call counters. A
200-pair two-pass regression proves reuse without changing evidence; the cache
remains bounded (about1.03GiB raw arrays/helper at384x512). The full formal
matrix uses the subsequent sealed source for every arm. Historical short runs
keep their original b1d55e3 seal and are excluded from full quality conclusions.


## 2026-11-01 final: native evaluation GT-v2 compatibility

All18 full runs and all63 native stages completed at sealed4689610 before
this integration. The native matrix trajectory evaluator now applies the
same evaluation-only GT SO3 SVD projection as the frozen external v2
protocol, preserving translation exactly and rejecting reflections/gross
non-orthogonality. Estimated poses still use strict validation. The helper
lives under src/flow_droid/evaluation and adds no tracking or mapping state.
Native provenance names actual helper/runner/evaluator hashes and
`integrated_native`, rather than imitating historical external script pins.
New trajectory reports atomically refuse overwrite; active input hashes
and all actual frame IDs are validated. The complete CPU suite passed
360 tests with39 environment skips (399 total). Three real geometry-run
trajectory evaluations are retained separately for parity against old v2
outputs; historical output files remain untouched.

The patch only changes evaluation code and its four regression tests.
The candidate helper's extra blank line at EOF was removed during actual
integration. Algorithm/source hashes are checked against4689610 after
integration, with this evaluation helper/script as the explicit exceptions.
See docs/experiments/localization-four-20261101.md for all completed data,
actual active-camera diagnostics, retained interruptions and limitations.

## 2026-11-02: hybrid render-camera validation compatibility

The scoped Task3 fix changes only `scripts/run_flow4d_hybrid_matrix.py` at runtime.
Expected render rotations now use the producer's scipy matrix/quaternion codec
at the existing1e-7 tolerance; raw source/refined/fallback checks and actual
trajectory metric calculations are unchanged. This resolves a confirmed exact
serialization rejection with maximum4.268457e-7 native float32 rotation drift.

An explicit SHA256-pinned, collection-only receipt permits exactly that one
controller replacement for the original immutable365-file batch seal. Clean
current/reviewed runtime trees, native/model/Python/evaluation/gate/input pins,
all36 real stage exits, existing link identity and process closure remain
required. Only missing derived evaluation links can be added after those checks;
original seal and worker/journal provenance remain untouched. Actual collection
HEAD, compatibility pin and newly created links are recorded separately in the
completion receipt. See `flow4d-hybrid-tracking-20261102.md` for the receipt schema,
command, CPU evidence and remaining parent-owned formal collection/review.

### 2026-11-02 scoped review round2

The authorized runtime exception now includes minimal collection-entry argument
glue in `scripts/evaluate_flow4d_hybrid_matrix.py`. The controller, actual evaluator
entry and nested matrix validation explicitly carry the same pinned compatibility
argument. Only these two hardcoded harness files can differ; all363 other sealed
runtime files remain exact. Every other evaluator function, including adapter
generation and metrics, remains AST-identical, and `evaluate_full_sequence.py`
remains byte-identical. The historical input-seal SHA256 is fixed in code and
required in the pinned receipt and actual bytes before and after collection.
Refreshed receipts cannot accept empty, omitted or replaced input pins. Focused
CPU validation passes41 tests, including actual collector re-entry and final
input mutation checks. Round1 evidence is retained; no formal collection was run.

## 2026-11-02 final: per-input hybrid tracking and closed-batch collection

Artifact root: [localization_hybrid_tracking_20261102](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102). The first independent V4 full audit passed at collector814. Whole-branch reviewc31d413..0286c1a is performed; final acceptance must satisfy the post-commit record requirement below.

The full12-train/24-render matrix keeps native experimental source3559dedeea6696f1e5bcb08ceec6a4c0913171b7. The new opt-in mechanisms are per-input measured-RGBD/bidirectional-RAFT bounded initialization (Flow4D-inspired, not exact IRLS) and a temporary15-step camera solve against a strictly past frozen static map. Frontend accepted bootstrap+BA stays active. U/affine/DINO, keyframe/local BA, GMM and retention remain fixed; loop/global/final BA are off. Mapper camera windows remain0. Selected correction transport affects delayed insertion/birth/training cameras but never feeds into DROID. The inherited causal U interpolation defect remains unmodified in this paired batch and is documented as a limitation.

After all36 native workers returned0 and groups/controller closed, reviewed814e6bc762418e5038c5bfadff96a24f60e5b4b9 was fast-forwarded at the same worktree path. The final compatibility scope is **two harness files**, superseding the earlier round1 one-file scope: controller expected camera validation uses the exact producer matrix/quaternion codec; evaluator collection-entry glue explicitly forwards the pinned compatibility argument through nested checks. All363 other runtime files remain exact, all18 other evaluator functions are AST-identical, native `evaluate_full_sequence.py` is byte-identical and raw estimator matrices/scientific trajectory/image metrics are unchanged. The fixed historical input seal rejects omitted, empty or replaced input evidence. This is an evaluation/bookkeeping change, not an algorithm rerun or relabeling of3559 outputs.

The genuine immutable receipt [collection compatibility receipt](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/collection_compatibility_814e6bc.json) SHA256 `e6fb77238c2212651ade85a4b7375e99506cc2b49fde3ff3b2aa32d6a808b200` binds original source seal `5c61eb2a6210fb9c9f1fed7cbe0497fde7360e05c9b7f4be834542dfaf675b29`, input seal `c9414b1db0abd65b1ba3680e2e091bdcf2e95210bee337afafd60664bc683611`, reviewed814 and source-only approval `840482382cd84a371ea02d79d2c4a70993664709093a97e6bb42556918ab39e8`. Primary collect returned0 (109.098 s); completion receipt records collection HEAD814,36 successful native exits and0 live groups. Seven missing derived links were added; no existing links or4149 protected entries changed. Original seals, launch/bundle, native outputs, metrics and failures remain retained.

Exact clean external814 full CPU validation returned0:476 discovered,437 passed,39 existing environment skips;24.008 s unittest,28.903 s wall. Log SHA256 `48a65c376a845a8c7179db40c3e6e5bc84d73705402931940c637dbbd5c18edb`. Native gates remain the separate160/final20 and frozen-map invariance evidence. No extra whole-suite repetition is required for exact fast-forward/docs-only descendants without code/test changes or failure.

The first genuine independent V3 full audit exited1 at its exact required-manifest gate before numerical computation; [failed evidence](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/run_v3_20261102T093557_675384Z/audit.json) is retained. V4 explicitly adds the actual `flow4d/mapping.jsonl`, `flow4d/refinement.jsonl` and `flow4d/refinement_work.json` required pins while retaining exact set/path/hash checks and unchanged scientific math/tolerances. The [independent scoped review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/audit_manifest_fix_v4/independent_review_v4.json) approved that boundary and verified38 actual passing synthetic tests/56 new subcases. The subsequent [actual V4 full audit](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/run_v4_20261102T095138_487225Z/audit.json) returned0 with no errors, all12 scene/arm records/24 renders,340 pins,84 trajectory/480 reconstruction CSV rows reproduced; SHA256 `be704e72427d9553bfd81dff52bba766f503784eb11725672ca0821d273652a4`. Its [settled postflight](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/independent_audit/execution_v4_20261102T095131_736840Z/verification.json) verifies clean unchanged814,0 live groups,108 trajectory scopes/2268 checks and no scientific disagreements; SHA256 `ebbb9cc34bece4980740e3b4155cf573d503adfa5012411c95c7ccfd91b771f5`. Native per-frame image kernels and pixels are not recomputed by this CPU audit.

Original814 top-level derived copies and the12-trajectory/36-literal-link archive are retained before later docs HEAD changes; archive SHA256 `ad122a838e070af3c882c7825fdb0e6c326facc59deffb09a242641228a35896`, manifest `1d9bbd86f9d6b4df8bbef5e82b6d542da938467af08fc525ce71351c34ec60c0`. The [completed whole-branch review](/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/review.json) coversc31d413..0286c1a with `APPROVED_WITH_MINOR`,0 Critical/0 Important/1 Minor, SHA256 `c5c27023eb23f3aebb63bf72d82299f53df462162bc265ee163ea00781174166`. Its sole M1 is addressed by masking all three documented accepted reproduction commands to physicalGPU1 (`CUDA_VISIBLE_DEVICES=1`) while retaining logical `cuda:0` configs. The expected single scoped re-review record directory is `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/analysis/final_branch_review_v1/scoped_rereview_v1/`.

This final docs-only wave leaves all365 runtime bytes and tests identical to814. **Post-commit requirement:** `/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102/source/final_acceptance.json`, once issued, is authoritative for actual final HEAD, scoped re-review, actual CPU collection/completion/compatibility, V5 full audit, final bundle and SDD archive/hash/cleanup receipts. Require final completion.collection_head and audit source state to equal final HEAD. These are requirements, not claims of future gate execution or success; original814 evidence and failed historical attempts remain retained.
