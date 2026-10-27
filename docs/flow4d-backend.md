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
   U>.7 supplies dynamic candidates (`~motion_mask`), not semantic labels or
   proven motion. No YOLO or per-Gaussian learned uncertainty is instantiated.
5. Original initialization, window/historical RGB-D optimization, bidirectional
   rendered flow, silhouette loss, topology and refinement are used. Pose
   updates are disabled (`pose_window=0`); backend exposure remains optimized.

The original code and exact compatibility patches are documented in
[`reference/SOURCE.md`](../src/flow_droid/mapping/reference/SOURCE.md).
Original frame-normalized GMM is the reference; Fourier is a pending controlled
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
full-trajectory ATE/RPE. It explicitly leaves causal-online ATE unavailable:
the current run format does not retain that trajectory. Scale is fixed at one;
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

## Scope of evidence

Current results are in
[`experiments/flow4d-reference-2026-10-27.md`](experiments/flow4d-reference-2026-10-27.md).
They are retained-keyframe training-view results, not all-frame/new-view or
independent 3D surface accuracy. Dynamic GT, long occlusion/start-stop behavior,
nonrigid historical pose changes, full-sequence/multiple-seed quality and new
scale-free localization acceptance remain unverified. Backend archives RGB-D
and flow on CPU; native compatibility cameras and masks still retain some GPU
storage, so long-sequence memory/efficiency must be profiled before claims.
