# Flow4D shared-backend reference, 2026-10-27

## Scope and protocol

DROID-W localization/DINO/affine/2D U remains upstream. All mapping is the
original Flow4D shared static/dynamic offset+GMM map with measured RGB-D.
The native DROID static mapper is not constructed. There is no YOLO or map
feedback, loop/global BA or backend pose optimization. Compatibility patches
are listed in `src/flow_droid/mapping/reference/SOURCE.md`.

One environment: `flow-droid`, Python 3.10.22, torch 2.1.0+cu118, CUDA 11.8,
PyTorch3D 0.7.9; existing pose-aware rasterizer. This is one seed (43), BONN
balloon prefix 140 inputs, 18 retained keyframe training views (last ID137).
It is not new-view, full-frame interpolation or independent 3D surface evidence.

## Final-code run

```bash
python run.py --config configs/flow_droid/flow4d_backend.yaml --seed 43 \
  --max-frames 140 --output Outputs/flow4d_shared_final_20261027
```

Exit 0. Actual budget: 1050 initialization + 17×50 mapping = 1900 steps,
followed by original 1500 refinement iterations (up to ten sampled views each).
Temporal normalization uses frame/140. Final map: 14,247 static + 5213 dynamic
= 19,460 Gaussians. Full wall clock: 570.50 s including loading, tracking,
mapping, refinement, exports and original final trajectory filling/evaluation.
Do not call this online FPS or compare it to a run without refinement.

| Metric | Before refinement | After 1500 refinement |
|---|---:|---:|
| Original valid-RGB-D masked PSNR | 28.769 dB | 34.226 dB |
| Full-image raw rendered RGB PSNR | 26.538 dB | 31.186 dB |
| SSIM, original full-image formula | .8830 | .9370 |
| Original raw accumulated-depth L1 | .05168 m | .03993 m |
| Expected-depth (`depth/opacity`) L1 | .05408 m | .05608 m |
| Diagnostic full-image exposure-corrected PSNR | 27.191 dB | 29.692 dB |

Metrics are per-view means. Original Flow4D evaluation clamps raw rendered RGB,
selects nonzero RGB with valid measured depth for PSNR, and uses accumulated
depth for depth L1. The original offset refinement fits raw RGB, so applying
the earlier mapping exposure afterward is a different diagnostic. Expected
depth is slightly worse after refinement: raw-depth improvement does not prove
independent surface accuracy. Do not present masked 34.23 dB as full-image PSNR.

Retained under `Outputs/flow4d_shared_final_20261027/bonn_balloon/`:

- `cfg.yaml`, `video.npz`, original trajectory outputs;
- `flow4d/mapping.jsonl`, `before_refine.pt`, `flow4d_map.pt`;
- each phase: 72 decoded RGB/motion PNGs and 54 depth/opacity NPZs;
- phase `metrics.json`, `full_rgb_diagnostic.json`, `verification.json`.

Checkpoint replay rendered the original masked PSNR exactly within 1e-4 for
both before/final archives. All model/offset tensors are finite; every temporal
row count matches the 5213 dynamic flags. Source hashes captured at backend
construction match the final runtime files. The run was executed on a dirty
working tree based on 6b972d8; the source hashes identify the final implementation,
not that earlier commit by itself.

## Frontend isolation

Against the earlier 140-frame mixed-backend run
`Outputs/u2d_flow4d_online_20261027/bonn_balloon/video.npz`:

- 18 keyframe timestamps identical;
- raw pose-matrix maxabs difference 1.9491e-5;
- original U-buffer maxabs difference 1.0610e-5.

Tracker/frontend/factor_graph/depth_video/motion_filter files are unchanged by
this task. These differences are a regression diagnostic, not a fresh SE(3)
ATE/RPE or multiple-seed localization acceptance. Original final trajectory
utilities can fit scale; they must not be reported as scale-free evidence.

## Fixed trajectory replay

```bash
python scripts/replay_flow4d.py \
  --video Outputs/flow4d_shared_final_20261027/bonn_balloon/video.npz \
  --output Outputs/flow4d_fixed_matched_20261027/bonn_balloon \
  --device cuda:1 --refine-iterations 0
```

Exit 0. Manifest: 18 nodes, temporal horizon140, exact source video SHA-256,
measured RGB-D, no dataset GT pose used. Replay before refinement: PSNR28.927,
SSIM.8784, raw-depth L1 .04959m, expected-depth L1 .05177m. Backend replay
time117.71s excludes frontend; torch allocated peak742,507,008 bytes is a
single replay-process/device measurement, not total SLAM/C++ GPU peak.

The matched replay is consistent with online map behavior. Original stochastic
birth sampling is retained and online historical poses/U can evolve, so this
does not isolate one mechanism's gain. `flow4d_fixed_replay_20261027` is an
earlier diagnostic with horizon358 and is superseded for matched comparison;
the replay script now inherits the source run's max_frames (regression tested).

## Review and tests

Fresh read-only review found three Important issues, fixed in one pass with
RED→GREEN regressions: last-dynamic pruning alignment, empty depth metric
support preventing save, and adapter substitutions for original flow-offset /
insertion logic. Source auxiliary routines are now ported. A separate source
singleton-KNN failure reproduced inf scale/CUDA illegal access and is fixed.
Projection calibration, static/dynamic xyz gradients, frozen camera gradients,
mask polarity, pose common-gauge revision and KNN translation are also covered.

Final full suite: **66/66**, actual CUDA and RAFT included. Staged whitespace
check passes. This is
not a three-seed/full358-frame acceptance or evidence of equivalence to the
paper's frontend/masks/budget. Fourier, memory optimization, motion-mask
calibration and start/stop/occlusion need subsequent controlled comparisons.

## Historical development runs

- `flow4d_shared_smoke_20261027`: 110 frames, 14 nodes, 2-iteration budgets;
  lifecycle only, not quality evidence.
- `flow4d_shared_reference_20261027`: earlier scene-flow/opacity insertion
  adapter, before source-helper restoration. Before/after masked PSNR28.639 /
  34.473; raw depth .05222/.04216m. Preserve it as development evidence;
  it is not the final code and not an isolated ablation of the compatibility fixes.

The old 19.86 dB mixed-backend number used another metric and no final refinement.
Comparing it directly to masked/refined 34.23 dB would be misleading.
