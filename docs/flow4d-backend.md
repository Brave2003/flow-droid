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

## Scope of evidence

Current results are in
[`experiments/flow4d-reference-2026-10-27.md`](experiments/flow4d-reference-2026-10-27.md).
They are retained-keyframe training-view results, not all-frame/new-view or
independent 3D surface accuracy. Dynamic GT, long occlusion/start-stop behavior,
nonrigid historical pose changes, full-sequence/multiple-seed quality and new
scale-free localization acceptance remain unverified. Backend archives RGB-D
and flow on CPU; native compatibility cameras and masks still retain some GPU
storage, so long-sequence memory/efficiency must be profiled before claims.
