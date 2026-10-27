# Paired reconstruction and rigid-only trajectory evaluation

## Protocol

BONN balloon, first 140 reader-associated RGB-D inputs, seed43, original
DROID-W uncertainty/affine/local BA, no loop or global BA. C2W in meters;
explicit dataset frame IDs; SE(3) alignment, scale fixed at one. RPE uses
consecutive available poses and records actual frame pairs. The full trajectory
is produced by offline filling; causal per-frame tracking ATE is unavailable.

The map run is retained historical evidence at `a24d8fb`; its reconstruction
has not been rerun or changed by this evaluation patch. The fresh control uses
the same tracking/camera/dataset/seed/frame-limit/device/fast-mode settings,
with mapping disabled. GT exports are byte-identical; both select identical
18 keyframes. This establishes a matched tracker-only control, not a baseline
of DROID-W's native Gaussian reconstruction.

## Results

| Run / evaluated poses | Count | ATE RMSE m | RPE translation RMSE m | RPE rotation RMSE deg |
|---|---:|---:|---:|---:|
| DROID-W tracker-only, offline-filled | 140 | .0405198122 | .0100877447 | .29855669 |
| DROID-W + shared Flow4D map, offline-filled | 140 | .0405207887 | .0100880256 | .29856709 |
| DROID-W tracker-only, final keyframes | 18 | .0420652138 | .0237226747 | .43856965 |
| DROID-W + shared Flow4D map, final keyframes | 18 | .0420658013 | .0237228319 | .43856009 |

Localization is effectively unchanged on this one short sequence/seed; there
is no evidence of a tracking gain. Independent `evo` rigid-only alignment gives
ATE .04052078874591665, matching the new evaluator (.04052078874591669).
These numbers must not be compared with prior 358/439-frame or scale-fitted
results as though they used the same protocol.

The retained map's reconstruction is 18 training views, 1050 initialization,
50 iterations per later keyframe, 1500 refinement:

| Phase | Masked raw PSNR dB | SSIM | Raw depth L1 m |
|---|---:|---:|---:|
| Before refinement | 28.7695 | .88297 | .051676 |
| After refinement | 34.2260 | .93699 | .039933 |

Expected depth and exposure-corrected metrics remain separate in the original
report. Original Flow4DGS matched tracking **and reconstruction** remain pending;
archived efficient-SLAM outputs are not substituted for the original baseline.
No new quality/exposure/uncertainty algorithm is validated by these numbers.

## Retained evidence and reproduction

Paths are relative to DROID-W:

- `Outputs/flow4d_shared_final_20261027/bonn_balloon/paired_evaluation_se3_20261027.json`
- `Outputs/flow4d_tracking_control_20261027/bonn_balloon/paired_evaluation.json`
- `Outputs/flow4d_paired_smoke_20261027/bonn_balloon/paired_evaluation.json`

```bash
python run.py --config configs/flow_droid/flow4d_tracking_control.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_tracking_control
python scripts/evaluate_run.py --run-dir Outputs/new_tracking_control/bonn_balloon \
  --system droid-w --output Outputs/new_tracking_control/bonn_balloon/paired_evaluation.json
python scripts/evaluate_run.py --run-dir Outputs/flow4d_shared_final_20261027/bonn_balloon
```

Actual GPU lifecycle smoke: 110 inputs, 14 map nodes, 2-iteration smoke budgets;
rendering-camera ATE .03650033m and offline-filled ATE .03499812m are saved
automatically alongside reconstruction. This checks wiring, not map quality.
The original run logs emit a leaked-semaphore warning at interpreter shutdown;
both runs exit successfully. No lifecycle change was made in this patch.

## Verification / review record

CPU regression tests cover gauge invariance, visible scale error, association,
original Flow4D imports and independent missing-GT/short-trajectory handling.
Fresh review identified missing-GT shutdown failure, silent truncation when GT
is shorter and short-keyframe failure hiding full-trajectory results. All three
were reproduced with failing tests and fixed. No original results overwritten.
Final verification: 76/76 tests pass (including actual CUDA reference tests),
`./scripts/activate.sh` passes, and `git diff --check` is clean.
