# Flow4D mapping restoration

The approved scope is DROID-W localization/static mapping plus Flow4D-style
dynamic mapping, using frontend 2D uncertainty instead of YOLO. This document
is the implementation ledger; the reference is Flow4DGS-SLAM @ecb4e94.

1. Restore reference RGB-D loss (full-image masked mean, alpha=.9), dynamic
   emphasis in the first half, silhouette BCE and bidirectional rendered flow
   in the second half. Test numerical equivalence and gradient boundaries.
2. Restore newest-three/overlap window (eight), two sampled historical views,
   closest-previous-keyframe flow, joint optimization of selected time offsets,
   and separate initialization/mapping budgets. Keep observations/flow on CPU
   outside the active iteration and use a private sampler RNG.
3. Restore screen-gradient accumulation, clone/split/prune scheduling and
   aligned dynamic attributes, all timestamp columns and Adam states. Never
   prune static parameters from this branch or reset dynamic opacity because
   it is absent from the current window.
4. Export static/dynamic/joint RGB, depth and candidate/mask images. Run the
   full suite, real GPU sequence, inspect artifacts and obtain a fresh review.

Ruling: execute on the already isolated feature/u2d-flow4d branch; preserve
untracked user files. No second worktree is necessary for this continuation.

Ruling: retain Fourier temporal appearance and GPU-conscious timestamp storage
as requested. This is a port of the offset mapping workflow, not bitwise
reproduction of Flow4D's GMM implementation or its camera optimizer. DROID-W
owns static geometry, poses and exposure; dynamic steps consume frozen copies.
Depth is measured RGB-D for dynamics; native static estimated depth is unchanged.
Their known disagreement remains an explicit quality risk, not hidden by GT.

Ruling: retain forward/backward visibility checks from the current adapter.
They reject occluded flow observations; they do not weight RGB-D by uncertainty.
Use raw alpha-composited flow/depth like Flow4D in the training objective;
alpha-normalized depth is recorded separately as an evaluation diagnostic.

## Implemented workflow

`U2DBackend.prepare` preserves measured observations, computes bidirectional
RAFT once, propagates current offsets, establishes dynamic ownership, and
inserts uncovered high-U observations before native static birth. After native
static optimization, `update` consumes the frozen camera/exposure and runs:

- First observation: configurable initialization budget, default 1050 in the
  fusion YAML; RGB-D optimization and initialization densification every 100.
- Subsequent observations: 50 iterations; newest three views plus up to five
  overlapping older views, plus two random historical views per iteration.
- First half: RGB-D on the joint scene, candidate residuals doubled. Second
  half: ordinary RGB-D plus dynamic silhouette BCE and cached bidirectional
  closest-previous-keyframe rendered flow. All selected temporal offsets train.
- RGB-D uses reference full-image means and raw accumulated depth. Rendered
  flow uses raw alpha-composited NDC displacement with frozen static occlusion.
  Opacity/scale/rotation cannot evade flow supervision. The adapter retains
  forward/backward and measured-depth visibility rejection.
- Screen gradients accumulate from joint RGB-D renders. Clone/split first,
  then prune resulting geometry; reference gradient/scale/opacity thresholds
  and the 150-iteration/offset-50 mapping schedule. Cap growth at 50,000 points.
  All time columns, Fourier attributes, stable IDs, support and Adam moments
  follow topology changes. No dynamic visibility-count pruning/opacity reset.
- Historical observations/flow reside on CPU. Active images have a bounded
  device cache; temporal parameters remain on GPU with the existing 512-node
  limit. This is not a claim of constant memory in sequence length.

Removed the prototype's scene-flow fitting loss, previous-offset hold loss,
coverage penalty, Fourier penalty and half-weight previous-view loss. Lifted
RGB-D scene flow still initializes offsets, but no longer competes with the
restored rendering objective as a separate fitting term.

Model optimizer groups use reference offset (.0008), appearance (.0025),
opacity (.05), scale (.005) and rotation (.001) rates; Fourier groups use .001.
Reference xyz is fixed in this adapter, so its exponential xyz LR schedule
has no trainable parameter to update. Existing sigmoid RGB/Fourier appearance,
pixel-footprint birth scales and alpha=.9 births remain adapter choices,
not exact reference SH/GMM/nearest-neighbor/alpha=.5 initialization.

Artifacts: `u2d/dynamic.jsonl` records each mapped node, actual iteration count,
initialization flag, phase counts, selected window/history IDs, topology changes,
flow pixels and loss terms. `renders/<frame>_{static,dynamic,joint}.png` saves
exposure-corrected RGB; matching `_depth.npz` contains raw accumulated depth,
alpha-normalized expected depth in meters and opacity. Candidate and rendered
dynamic-alpha PNGs are also saved. These are mapping-time snapshots; evaluating
historical views of the final checkpoint requires re-rendering that checkpoint.

## Verification ledger

- Task 1–3: implementation complete; numerical objective, full-image flow mean,
  CUDA alpha compositing/occlusion, window/history gradients, RNG isolation,
  CPU observation storage, topology/Adam/support and artifact tests pass.
- Final review: one Important finding, size pruning before splitting. Fixed
  with `test_oversized_high_gradient_parent_splits_before_size_pruning`
  RED→GREEN for both world-scale and screen-radius cases.
- Additional integration finding: native static optimization changes historical
  exposure, but the dynamic window kept old snapshots. Fixed by one-way
  `refresh_exposures` in the mapper hook, with an actual two-node CUDA mapper
  integration regression RED→GREEN. Full suite: 53/53.
- Numerical cross-check against the actual reference `get_loss_mapping_rgbd`
  source (isolated function AST, CUDA finite RGB-D fixtures): both ordinary
  and dynamic-emphasized objectives agree within 1e-7 absolute tolerance.
- Pre-review development run (retained, not final acceptance):
  `Outputs/u2d_flow4d_restore_20261027/bonn_balloon`, 100 inputs, 13 nodes,
  1050+50 budgets, wall 321.32 s. Same-final-map training-view diagnostic:
  static/joint PSNR 17.040/23.201 dB, expected-depth L1 .6647/.6345 m.
  The topology fix is absent from that run; do not cite it as final code.
- Topology-fixed, pre-exposure-sync run:
  `Outputs/u2d_flow4d_restore_final_20261027/bonn_balloon`, 100 inputs, 13 nodes.
  Training-view static/joint PSNR 16.900/23.222 dB; expected-depth L1
  .6675/.6931 m. RGB improves while depth is worse: quality acceptance has
  not passed. Despite the directory name, the exposure-sync patch is absent.

Final: minor (deferred): v1 model checkpoints lack the new densification
statistics and are not supported by the v2 loader. Preserve old artifacts;
do not treat them as v2 resumable archives.

Final: minor (deferred): explicit validation of nondefault zero initialization
budgets/topology intervals and window/offset bounds remains incomplete. Use
the checked-in configurations; malformed custom values can skip work or fail.

Final: minor (deferred): retain existing adapter alpha=.9 births rather than
reference .5; birth quality/occlusion needs an independent controlled ablation.

Final: minor (deferred): logged `seconds`/peak memory are prepare+optimization,
excluding subsequent image/depth artifact generation. `/usr/bin/time` measures
the complete command including export and original final evaluation/filling.

Final: Ruling: reviewed gradient isolation, row/time/Adam alignment, bounded
image caching, private RNG and bootstrap visibility are supported by tests;
retain the implementation. These checks do not establish long-sequence memory
or reconstruction quality, which require separate runs. The private sampler
seed defaults to 43 independently of the process seed; record this distinction
when varying seeds.

Final: Ruling: initialization belongs to the first observation, not the first
later dynamic birth. Retain the reference observation lifecycle; a late object
receives normal mapping budget, so rapid first-appearance fitting is unverified.

## Final-code online verification, 2026-10-27

```bash
conda activate flow-droid
python -m unittest discover -s tests -v
python run.py --config configs/flow_droid/u2d_fusion.yaml --seed 43 \
  --max-frames 140 --output ./Outputs/u2d_flow4d_online_20261027
```

- Actual run: exit 0, 140 inputs, 18 mapped keyframe nodes (last frame 137),
  including post-bootstrap online updates; 1050 initialization + 17×50
  mapping steps = 1900. The latter nodes use eight-window views and two
  sampled historical views per iteration. `history_frames` logs the union
  sampled within the node, not a claim of optimizing the whole union each step.
- Final map: 172,910 native static and 26,194 dynamic Gaussians. Across topology
  events: 4344 clones, 3344 split parents, 17,494 pruned rows (split parents are
  counted separately). All attributes/support/Adam/time columns remained aligned.
- Artifacts: 90 PNGs (three RGB modes plus candidate/dynamic alpha per node),
  54 depth NPZs. PNG decoding, finite depth/model tensors and checkpoint
  restoration verified. All recorded runtime source hashes match the final code.
- `/usr/bin/time -v`: full wall 472.64 s. Prepare+optimization logs total
  376.97 s, excluding image export. Mapper-process torch allocated peak
  2,481,262,080 bytes; this excludes the complete frontend and non-torch CUDA
  allocations. It is not system GPU peak and is not an efficiency improvement.
- Same-final-checkpoint, 18 training views: static/joint PSNR
  **16.443/19.864 dB**; alpha-normalized depth L1 **1.0447/1.1152 m**.
  These are no-scale-alignment raw measured-depth comparisons, without a GT
  dynamic partition or held-out/new views. Do not compare directly to the
  earlier 100-frame/13-node means or attribute their difference to exposure.
- Durable generated evidence in the run: `u2d/workflow_verification.json`,
  `u2d/training_view_diagnostic.json`, `u2d/dynamic.jsonl`, checkpoint,
  effective `cfg.yaml`, `video.npz` and image/depth artifacts.
- Final full suite: **53/53**, actual CUDA/RAFT tests included; `git diff
  --check` passes. Existing upstream storage/meshgrid/nvrtc/semaphore warnings
  remain; this run exited normally. No new localization/ATE/RPE or three-seed
  acceptance claim is made. Tracker/frontend/factor_graph/depth_video/
  motion_filter sources are unchanged by this continuation.

**Status: Flow4D offset-window rendering/optimization workflow restored and
verified end-to-end, with the explicit adapter boundaries above. Reconstruction
quality and speed acceptance have NOT passed.** Next quality investigation must
first resolve measured dynamic versus native estimated static geometry,
occlusion and temporal fitting under fixed poses/budgets, rather than adding
more uncertainty models. No YOLO, 3D uncertainty or frontend feedback was added.
