# DROID-W frontend / Flow4DGS shared backend

Use `configs/flow_droid/flow4d_backend.yaml` for the new implementation. The
old `u2d_fusion.yaml` is the historical mixed native-static/dynamic prototype,
not the recommended reconstruction profile.

## Runtime ownership

1. Original DROID-W performs tracking, local BA, DINO/affine and 2D uncertainty.
   Loop/global BA remains disabled. There is no map-to-tracker feedback.
2. The adapter reads keyframe poses/U through the existing tracker pipe,
   acknowledges messages, buffers five keyframes and drains all pending work
   at tracking end. Historical pose/U corrections are consumed one-way.
3. Both static and dynamic mapping use the same measured RGB-D depth and
   calibrated camera. The single Flow4D map owns trainable canonical xyz,
   SH color, scale, opacity, dynamic flags, per-keyframe offsets and GMM.
4. `motion_mask=True` means static, matching original Flow4D conventions.
   In the default profile U>.7 supplies dynamic candidates (`~motion_mask`),
   not semantic labels or proven motion; no YOLO model or per-Gaussian learned
   uncertainty is instantiated.
5. Original initialization, window/historical RGB-D optimization, bidirectional
   rendered flow, silhouette loss, topology and refinement are used. Pose
   updates are disabled (`pose_window=0`); backend exposure remains optimized.

For mask-source comparisons, `mapping.flow4d.mask_source` may be `none` or
`yolo`. These policies affect mapping only and remain unchanged when stored
camera poses or frontend uncertainty are revised. `none` assigns all pixels
to the static mask; `yolo` reads a boolean `dynamic` array at the reader's
resolution from `<mask_cache>/<frame_id>.npz`. Online tracking and intermediate
observations can select different frame IDs from an earlier run, so the cache
must cover every possible input frame. Missing or malformed masks fail rather
than falling back to uncertainty. The default U/Motion Support path is unchanged.

The original code and exact compatibility patches are documented in
[`reference/SOURCE.md`](../src/flow_droid/mapping/reference/SOURCE.md).
Original frame-normalized GMM is the reference; Fourier is an opt-in controlled
comparison. There is no seconds/300 temporal basis in this profile.

## Run and inspect

Use the existing `flow-droid` environment and pose-aware rasterizer:

```bash
conda activate flow-droid
python -m unittest discover -s tests -v
python run.py --config configs/flow_droid/flow4d_backend.yaml --seed 43 \
  --max-frames 140 --output Outputs/flow4d_new_run
```

The checked-in profile uses `cuda:3` for mapping on this four-GPU workstation;
change `mapping.flow4d.device` for another machine. Tracking retains its original
device. Mapping requires the existing Open3D, PyTorch3D KNN and local RAFT
weights. No second Python environment or alternate rasterizer is used.

Budgets are explicit: 1050 initialization, 50 iterations per subsequent mapped
node, and 1500 refinement iterations. `mapping.flow4d.refine_iterations: 0`
disables refinement. The inherited native `mapping.Training`/`u2d` settings do
not control this backend; its effective Flow4D configuration is in checkpoints.
The verbatim source `bonn.yaml` retains unused frontend/Yolo/dataset fields;
the adapter uses DROID's reader and U, and never constructs that frontend.

Under `<run>/<scene>/flow4d/`:

- `mapping.jsonl`: mapped input frame ID, actual budget, births, static/dynamic
  counts, selected window, depth source, timing and last window objective.
- `before_refine.pt`, `flow4d_map.pt`: separate before/final tensor, offset,
  GMM, optimizer, camera, source-hash and configuration archives. Saved before
  metrics/export so an evaluation failure cannot erase the reconstruction.
- `before_refine/`, `after_refine/`: static/dynamic/joint RGB PNGs, accumulated
  depth/opacity NPZs, candidate masks and separate `metrics.json`.

Original metrics use uncorrected rendered RGB on valid RGB-D pixels and raw
accumulated depth. Expected depth (`depth/opacity`) and exposure-corrected
full-image PSNR are separate diagnostics. Do not interchange these protocols.
Frames with no valid depth have null supported metrics, not zero or NaN.
New runs also save `rendering_poses.npz` and rigid-only ATE/RPE in each phase's
`metrics.json`, using the actual rendering cameras and reader-associated GT
only during evaluation. Missing GT or underconstrained trajectories produce
null metrics with a reason. These retained-view poses are not online tracking.
`final_gs.ply` is a canonical snapshot; offsets/GMM are needed for 4D rendering.
The archive is not an implementation of full SLAM process resume.

## Fixed trajectory verification

```bash
python scripts/replay_flow4d.py \
  --video Outputs/flow4d_new_run/bonn_balloon/video.npz \
  --output Outputs/flow4d_replay/bonn_balloon --device cuda:1 \
  --refine-iterations 0
```

This reads final DROID poses/U and measured sensor observations; dataset GT
poses and mono depth never enter optimization. It inherits `max_frames` from
the source run's `cfg.yaml` so the frame-normalized temporal horizon matches.
Without that config, specify `--time-horizon-frames`. The manifest records the
actual horizon and video/script hashes. This is offline replay, not causal
online localization. Original stochastic birth sampling is retained; matching
poses alone does not fix birth membership or establish single-variable gains.

## Paired reconstruction / tracking evaluation

New full Flow4D runs automatically save `<run>/<scene>/paired_evaluation.json`.
This groups before/after reconstruction with final-keyframe and offline-filled
full-trajectory ATE/RPE. Default runs leave causal-online ATE unavailable;
the opt-in causal path below records it independently. Scale is fixed at one;
the inherited `traj/metrics_*.txt` uses a different protocol and is not the
comparison result. JSON includes per-frame ATE and actual RPE frame pairs.

```bash
# Re-evaluate existing runs; outputs must be new files.
python scripts/evaluate_run.py --run-dir Outputs/run/bonn_balloon \
  --system flow-droid --output Outputs/run/bonn_balloon/paired_se3.json
# Matching original DROID-W tracker, mapper disabled:
python run.py --config configs/flow_droid/flow4d_tracking_control.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_tracking_control
python scripts/evaluate_run.py --run-dir Outputs/new_tracking_control/bonn_balloon \
  --system droid-w
# Read original Flow4D's own saved C2W matrices and rendering aggregates:
python scripts/evaluate_run.py \
  --flow4d-trajectory ../Flow4DGS-SLAM/results/run/plot/trj_final.json
```

Compare Flow4D on reconstruction **and** tracking; compare DROID-W on tracking.
Use identical input ranges and camera/depth calibration. `--end-frame` is
exclusive and filters tracking only; reconstruction summaries keep their
original evaluated frames and are never relabeled as cropped results. Original
Flow4D aggregates do not retain evaluated frame IDs, so their views, masks and
optimization budgets require verification before claiming a matched comparison.
Default GT is exported `gt_poses.txt`, whose rows follow the dataset reader.
`--gt` accepts that registered TUM format, not raw unassociated groundtruth.
Fixed-pose replay reports its rendering trajectory's error; it inherits the
input poses and cannot demonstrate better tracking.

## Experimental RGB-D tracking prior

The default frontend uses predicted metric depth, even for RGB-D input.
`tracking.depth_prior: sensor` instead supplies measured depth to the existing
BA prior buffers and skips loading the monocular depth network. Original DINO,
affine, uncertainty, graph and BA equations stay intact. Invalid depth remains
zero/unconstrained. Registered depth receives the same full-resolution
geometric undistortion as RGB, with nearest depth sampling, then resize/crop.
Both tracking and mapping consume this rectified depth in sensor mode.

```bash
# Tracker-only experiment:
python run.py --config configs/flow_droid/flow4d_sensor_tracking.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_sensor_tracking
# Complete shared Flow4D backend, original map/refine budgets:
python run.py --config configs/flow_droid/flow4d_sensor_backend.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_sensor_map
```

This remains opt-in: ATE improves, but current translation RPE regresses.
It requires `metric_depth_reg: true`; native DROID Gaussian mapping is not a
supported sensor-mode profile. Cached `mono_priors/depths` retains the inherited
directory name, but contains measured depth in this mode when saving is requested.
`video.npz` likewise retains its historical `mono_disps` field name; interpret
it using `tracking.depth_prior` from the saved config. Missing sensor pixels
are not filled with predictions. See the depth-prior experiment report for
matched results and unsuccessful alternatives.

## Causal per-frame tracking and depth reliability

These are experimental options; the default profile is unchanged.

1. Original MotionFilter computes features and selects sparse keyframes.
2. Original frontend local BA updates retained keyframes and uncertainty.
3. With `tracking.causal_tracking: true`, a retained current keyframe uses its
   current pose. Other frames reuse the existing features and filler solver
   against the two latest past keyframes, with constant-velocity initialization.
   No future keyframe, GT or map feedback is available to this solve.
4. The current frame occupies a temporary video slot. Sensor mode uses valid
   measured source disparities, falling back to optimized disparities at holes.
   Source disparities, temporary arrays and counter are restored afterward.
   Motion-only solves skip reference-depth upsampling/writeback; the original
   keyframe BA and default offline filler retain their old behavior.
5. Only original keyframes are sent to Flow4D mapping. Causal non-keyframes
   are logged, not inserted as additional map/temporal nodes.

`tracking.sensor_depth_filter: edges` excludes frontend prior measurements
whose 3x3 neighborhood contains a hole or has depth spread above
`max(0.03 m, 0.03 * depth)`. It retains original values on smooth surfaces;
it does not smooth/fill sensor depth, gate RGB reconstruction, alter backend
depth observations or replace the original 2D motion uncertainty.

```bash
# Learned-depth causal control:
python run.py --config configs/flow_droid/flow4d_causal_control.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_causal_control
# Sensor depth + reliability, tracker-only:
python run.py --config configs/flow_droid/flow4d_reliable_sensor_causal.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_reliable_causal
# Same candidate with original shared Flow4D mapping/refinement:
python run.py --config configs/flow_droid/flow4d_reliable_causal_backend.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_reliable_map
```

Every input gets one `causal_trajectory.jsonl` record: frame ID, status, C2W,
past reference IDs, tracker time, mapping wait, keyframe count and the most
recent depth-prior support statistics (with that prior's own frame ID).
Warmup poses are null. `causal_metadata.json` contains effective config, source
hashes, base commit, device visibility, completion/failure/interruption status,
counts, mean/P95 step time and Torch peak memory. It is separate from the
offline-filled trajectory. Paired evaluation reports causal coverage and the
offline trajectory on the same causal frame IDs, with no scale fit.

Offline filling is still executed for diagnosis; current runs therefore contain
both online local tracking and the old offline computation. No speed gain is
claimed. Full439 seed43 has 83 warmup records and 356 causal poses. Reliable
sensor improves ATE/RPE against raw sensor, but still regresses RPE against
the learned-depth causal control. It is not accepted as the new default.
See `docs/experiments/causal-depth-2026-10-27.md` for the matched evidence.

## Optional mapping quality studies

Defaults retain reference behavior. Profiles `flow4d_quality_{control,exposure,
consistent,anisotropic,expected_depth}.yaml` isolate seeded birth sampling,
persistent online exposure, consistent exposure refinement, weaker isotropy and
expected-depth loss. Run one mechanism at a time with the same video/U/poses:

```bash
python scripts/replay_flow4d.py \
  --config configs/flow_droid/flow4d_quality_control.yaml \
  --video Outputs/source/bonn_balloon/video.npz \
  --output Outputs/new_quality/bonn_balloon --device cuda:1 \
  --seed 43 --refine-iterations 1500
python scripts/evaluate_reconstruction.py \
  --checkpoint Outputs/new_quality/bonn_balloon/flow4d/flow4d_map.pt \
  --source-run Outputs/source/bonn_balloon \
  --output Outputs/new_quality/bonn_balloon/heldout_after --device cuda:1
```

The source run must retain `cfg.yaml` and `traj/est_poses_full.txt`. Held-out
evaluation uses all input frames absent from the map's temporal nodes, linear
offset/log-exposure interpolation and endpoint hold. No fitting or GT camera
poses are used for rendering. This is offline final-map evaluation, not causal
prediction or independent surface accuracy.

`scripts/refine_flow4d.py` forks a stage-tagged `before_refine.pt` with restored
map/exposure Adam state; `--consistent-exposure`, `--isotropic-weight 1` and
`--geometry-depth expected` select independent trials. It cannot resume online
mapping. Compare fork-start tensors and `refinement.jsonl` view order before
attributing differences. A refined map cannot be relabelled to another exposure
image model without retraining. Legacy archives lacking an explicit refinement
stage are rejected.

`observed` metrics use the image model actually trained in that stage. Original
raw masked PSNR and accumulated depth remain separate. Expected depth divides
by coverage; also inspect low-opacity support to avoid accepting transparent
maps. Expected-depth training needs an extra white-RGB render for correct native
opacity gradients. Candidate static/dynamic metrics use DROID U, not GT labels.
Training gains so far do not establish held-out RGB gains; keep these profiles
experimental. Evidence: `experiments/map-quality-2026-10-27.md`.

## Online quality and resource experiments

`configs/flow_droid/online_*.yaml` are independent backend experiments, not
accepted tracker configurations. Replay the same video with these profiles
using the commands above and `--refine-iterations 0`; evaluate unseen inputs
with `evaluate_reconstruction.py`. Keep initialization1050 and map50 as the
control. Final refinement is optional and must be reported separately.

- `memory_low`: release the offset mapping graph after backward, remove unused
  flow viewspace gradient retention/redundant clones, retain compatibility RGB
  on CPU, disable GPU caches. Model/offset gradients are preserved.
- `memory`: bounded RGB/flow GPU caching (32MiB each) plus memory practices.
  Caching trades memory for transfers; it is not necessarily lower peak VRAM.
- `fourier2`/`fourier3`: replace GMM opacity/rotation with a Fourier gate and
  SO(3) residual; offsets and explicit birth eligibility remain. `_calibrated`
  uses bias.4 instead of the historical saturating bias8. Fixed frame/nframes
  time, no changing origin/horizon. K=3 is larger than reference GMM per point.
- `sparse`: at most2048 centers, FB/depth visibility checks, source dense flow
  correction every4 eligible iterations. High-U remains a motion candidate.
- `birth_scale`, `selective_birth`, `plane`, `rigidity`, `contribution`: separate
  birth/geometry/neighbor/growth trials; no extra network or renderer package.
  The contribution score is a center proxy, not FastGS's footprint method.
- `views`:3 rotating window views +1 history view; refinement limit3 if used.
  Loss scale is compensated and the same compensation removed from density
  gradient statistics. Full-window visibility pruning is incompatible.
- `time_budget`: soft2s/node target with minimum20 steps and guaranteed dynamic
  work; minimum work may overshoot. Hybrid combinations must also execute a
  dense dynamic correction before stopping. Initialization is not truncated.

The pilot's selected combination is `online_selected_budget.yaml`: normalized
view rotation + low-memory mode,90 map steps/node, no final refinement.
`online_selected.yaml` is the50-step fast variant, with lower training-view
quality. `online_selected_fourier*.yaml` are separate frequency-basis trials.
The center-contribution proxy, sampled plane/rigidity and soft time truncation
are not included after validation. No selected profile has full live real-time
or multi-sequence acceptance; keep the original profile as the default.

With `profile_work`, `mapping.jsonl` records per-node phase CUDA-event elapsed
times, render/network/upload counts and component memory. `optimization.jsonl`
records each selected window/history set. Refinement has its own journal and
`refinement_work.json`. These fixed-pose pilots do not measure end-to-end FPS,
tracking backpressure or online map age. Dynamic offset/Adam storage still
grows with temporal nodes×dynamic points; no long-sequence memory bound is claimed.

Trial evidence: `experiments/online-efficiency-2026-10-27.md`; plan:
`superpowers/plans/2026-10-27-online-quality-efficiency.md`. Initial view-budget
and cache-only prototypes are retained separately from corrected trials.

## Joint target experiments (2026-10-28)

`joint_quality.yaml` applies the selected low-memory/view-budget mapping
settings to the **original learned-prior** DROID frontend. Earlier
`online_selected*` profiles inherit a sensor-prior study; they are not the
clean-frontend localization control. `joint_rectified.yaml` independently
rectifies the mapper's measured depth; frontend RGB/depth/BA stay unchanged.
This is optional and did not improve the first joint quality pilot.
`joint_structural.yaml` tests auxiliary online DSSIM at unchanged iterations;
it improves RGB but worsens depth/memory and remains experimental.

Denser **offline** map-time observations reuse the same mapper, saved DROID
estimated poses, original U at keyframes, and current-to-past RAFT-warped U
elsewhere. No new frontend or live pose feedback is introduced:

```bash
python scripts/prepare_mapping_observations.py \
  --source-run Outputs/your_tracking_run/bonn_balloon \
  --output Outputs/new_observations --device cuda:0
python scripts/replay_flow4d.py --config configs/flow_droid/offline_dense25.yaml \
  --video Outputs/new_observations/video.npz --output Outputs/new_dense_map \
  --device cuda:0 --seed 43
```

`offline_dense50.yaml` tests a higher optimization budget on the same schedule.
The stride3 diagnosis decouples camera keyframes from motion observations;
it is not an online solution or a real-time result. Count observation
preparation, CPU/GPU archives and extra time-node storage in the total cost.

For cross-system evaluation, pass a JSON list using `--frame-ids` that excludes
**all** compared systems' training nodes. `--trajectory-npz` reads exported
actual source-system cameras (`frame_ids`, `c2w`), rather than borrowing DROID
cameras for another map. Use identical explicit `--rectify-depth` settings
across methods; the evaluator otherwise follows the source dataset reader,
not the mapper's independent override. Checkpoints preserve render background;
older archives without that field retain their historical black background.
No evaluation-time exposure, geometry or pose fitting is allowed.

Evidence: `experiments/joint-target-2026-10-28.md`.

## Delayed live observations

`delayed_observations.yaml` brings stride3 intermediate observations into the
existing live mapper. It snapshots native DROID state before acknowledging a
tracker message and uses private native motion-only solves. It never reads
final trajectories for mapping or sends map state to tracking. Original
keyframe registry and default stride0 path remain. Historical extra cameras/U
follow endpoint corrections; the existing Flow4D optimization receives all nodes.

On this workstation run with `CUDA_VISIBLE_DEVICES=2,3`: frontend logical0,
mapper logical1. Inspect card occupancy first. `delayed_control.yaml` disables
extra nodes and final refinement for controlled before-refinement comparison.
The existing `refine_flow4d.py --view-limit 10 --isotropic-weight 1` can fork
the saved online pre-refinement map without changing its mapping-stage weight.

This retains12-keyframe warmup and5-keyframe mapping delay. Additional nodes
require a right keyframe; tails/camera-stop motion are not yet handled. It is
delayed mapping, not zero-lag or real-time acceptance. Runtime node/availability/
failure JSONL and all-input selection logs accompany the existing backend logs.
Evidence and exact GPU/work/quality limits:
`experiments/delayed-online-2026-10-28.md`.

`delayed_ssim005.yaml` is an archived, user-rejected experiment, retained only
for reproduction. It adds auxiliary online DSSIM at weight.05
(including initialization), with final refinement disabled for before-stage
comparison. Existing final refinement already uses L1/DSSIM. The pilot gains
.45dB before refinement at about7% extra map time but worsens depth there;
after identical refinement RGB is nearly tied and depth improves. Keep default0
and evaluate RGB, geometry and cost together. Evidence:
`experiments/online-ssim-2026-10-28.md`.

## Scope of earlier reference results

Current results are in
[`experiments/flow4d-reference-2026-10-27.md`](experiments/flow4d-reference-2026-10-27.md).
They are retained-keyframe training-view results, not all-frame/new-view or
independent 3D surface accuracy. Dynamic GT, long occlusion/start-stop behavior,
nonrigid historical pose changes, full-sequence/multiple-seed quality and new
scale-free localization acceptance remain unverified. Backend archives RGB-D
and flow on CPU; native compatibility cameras and masks still retain some GPU
storage, so long-sequence memory/efficiency must be profiled before claims.
