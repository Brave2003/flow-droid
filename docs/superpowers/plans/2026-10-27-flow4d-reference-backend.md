# DROID-W frontend / Flow4DGS backend implementation plan

User decision (2026-10-27): frontend is DROID-W; frontend 2D uncertainty
supplies backend motion masks; the entire static/dynamic backend follows
Flow4DGS. Supersedes retaining the native DROID static mapper in u2d_fusion.
Execution is authorized inline, including the previously proposed validation.

## Architecture and constraints

- DROID-W uncertainty/affine/local BA remain unchanged. Backend poses are
  read-only; mapping never writes the frontend pose, depth or uncertainty.
- One shared Flow4D Gaussian collection, original trainable xyz/SH/scale/
  opacity, dynamic flags, per-keyframe dynamic offsets and original GMM.
  Establish this reference first; Fourier/memory optimizations are later
  controlled comparisons, not bundled changes to the reference representation.
- Both static and dynamic births/losses use measured RGB-D depth. No mono
  prior depth enters the map. U<=.7 means motion_mask=True (static), U>.7
  means False (dynamic candidate); uncertainty is not semantic ground truth.
- Source model, renderer, mapping and refinement functions are ported under
  src/flow_droid/mapping/reference/ with explicit source hashes and mechanical
  compatibility changes. No runtime import from the read-only reference repo,
  duplicate rasterizer installation, new frontend or global module alias.
- src/flow_droid/mapping/flow4d_backend.py owns the integration; reference
  arithmetic stays in the port. src/flow_droid/mapping/flow4d_mapper.py adapts
  the existing tracker pipe/initialization/drain protocol, not a second pipeline.
- Existing native and u2d profiles remain historical opt-in controls. New
  flow4d_backend.yaml selects the shared Flow4D map explicitly.

## Task 1: reference model and renderer

- [x] Write tests: U mask polarity; trainable static and dynamic RGB-D
  gradients; original SH/opacity initialization; aligned per-frame offsets;
  whole-image birth coverage; raw rendered flow and frozen camera gradients.
- [x] Run tests RED, vendor reference sources with attribution, adapt imports
  and offset-only dependencies, run CPU/CUDA tests GREEN.

## Task 2: backend and lifecycle

- [x] Write tests for measured-depth-only inputs, original window RGB-D/flow
  optimization, exposure optimization, append/prune state integrity, checkpoint
  and static/dynamic/joint artifacts. No hard measured-depth gate on flow.
- [x] Integrate the original initialize_map/map/color_refinement, disable
  backend pose updates via pose_window=0, and bound image/flow caches on CPU.
- [x] Select this backend before constructing native Mapper; preserve tracker
  pipe acknowledgement, lag, bootstrap, tail drain and failure detection.

## Task 3: verification and evidence

- [x] Full tests and actual RGB-D sequence through bootstrap and online updates.
- [x] Shared-depth diagnostics, spatial birth coverage, actual motion-gradient
  statistics and original raw-depth/masked-PSNR plus separate normalized-depth
  diagnostics. Save before/after-refinement results and actual iteration counts.
- [x] Fixed DROID trajectory replay separates map quality from tracking; source
  metadata, seed, config, timings, process memory and artifacts retained.
- [x] Fresh read-only review, fix Important/Critical findings with regressions;
  commit locally on the existing feature branch. Do not claim reference quality
  equivalence without a matched reference run; report remaining gaps precisely.

## Review focus

All-static and all-dynamic frames; delayed dynamic births; changing historical
poses; topology alignment across GMM/offset rows; mapper crash or tracking end
while observations are queued; custom CUDA device; no usable measured depth.

Ruling: user explicitly replaced the native static mapper requirement. Keeping
the previous mixed-depth/frozen-static design would contradict this decision.
Use the original GMM reference initially; restoring Fourier is a later ablation.

## Progress / review ledger

- Original shared-map GPU tests, actual static/dynamic xyz gradients, correct
  projection calibration, mask polarity, null-depth metrics, sparse one-point
  birth, common-gauge revision and uniform KNN translation are covered.
- Independent review confirmed last-dynamic pruning misalignment and unsupported
  depth metrics causing failure before save. Both reproduced RED→GREEN.
- Review also required source motion/insertion fidelity. The strict scene-flow
  initializer and opacity-only birth policy were replaced with the original
  apply_flow_offset/insertion_mask/depth-fill/KNN routines. SOURCE.md records
  every mechanical adaptation and compatibility fix.
- Full suite: 64/64 tests, actual CUDA and real RAFT included. GPU sequence with
  final source/fixes is next; earlier smoke/development results are historical.
- Development run `Outputs/flow4d_shared_reference_20261027/bonn_balloon` used the
  earlier scene-flow/opacity insertion adapter, NOT the final source helpers.
  140 input frames, 18 nodes: before_refine PSNR28.639, SSIM.8788,
  raw depth L1 .05222m, expected depth L1 .05433m; after1500 refinement PSNR34.473,
  SSIM.9360, raw depth .04216m, expected depth .05713m. It is a development signal,
  not final-code acceptance or a single-variable attribution to depth.
- Ruling: retain original stochastic sampling rather than silently claiming
  bitwise deterministic replay. Seed/config and actual resulting tensors are
  retained; controlled representation comparisons must match birth membership.
- Ruling: original GMM/frame-normalized timing is the reference for this task.
  Fourier and larger-scale memory/efficiency comparisons remain pending; earlier
  seconds/300 Fourier results do not establish an equivalent representation.
- Reviewer set aside general nonrigid historical pose corrections beyond the
  common-gauge test, long-sequence memory, complete process reload and matched
  reference reconstruction equivalence. These remain explicitly unverified;
  the saved tensor archive is not a resume API for the SLAM lifecycle.

## Final verification

- Final-code online run: 140 inputs, 18 nodes, 1900 map steps, 1500 refinement;
  raw-depth/valid-RGB-D PSNR before28.769/.05168m, after34.226/.03993m.
  Full-image raw PSNR before26.538, after31.186. Expected-depth L1 before.05408,
  after.05608m. All runtime source hashes match, both checkpoints render back
  the saved metrics, and temporal rows remain aligned.
- Matched final-DROID replay: same source video and horizon140, PSNR28.927,
  raw depth .04959m before refinement. Earlier horizon358 replay is historical,
  not the matched control. Added a RED→GREEN horizon regression.
- See `docs/experiments/flow4d-reference-2026-10-27.md` for commands, protocol,
  retained artifacts, timings and limits; `docs/flow4d-backend.md` for usage.
- Single-seed/keyframe training views establish functional reference behavior,
  not paper equivalence, full localization or surface/motion acceptance.

Status: implementation and scoped verification complete; retained on
feature/u2d-flow4d for subsequent controlled work.
