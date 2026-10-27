# RGB-D frontend prior experiments

## Finding and scope

The existing tracker discards the reader's sensor depth; MotionFilter predicts
metric depth and supplies its inverse to the existing uncertainty-aware BA.
The map uses sensor depth. The 140-frame baseline has SE(3) ATE .04052m; a
diagnostic scale fit of 1.3377 reduces residual to .01709m. This scale fit is
diagnostic only and is never used in the accepted comparisons or optimization.

The experiment replaces only the frontend depth prior with sensor observations
and retains original DROID-W DINO/affine/uncertainty, local graph and BA. Loop
and global BA remain disabled. It is not a new uncertainty model or map feedback.
Default remains `learned`; `sensor` is an experimental opt-in.

Review identified RGB-only undistortion in the old reader. Bonn's
[official dataset description](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)
states that depth is registered to RGB. Sensor mode now applies the matching
full-resolution geometric warp to depth (nearest sampling, zero border) before
existing resize/crop. Both sensor-mode frontend and backend receive this depth.
The default learned profile's reader behavior is unchanged. First exploratory
unrectified sensor results are retained but superseded for acceptance.

## Tracking evidence

Same balloon dataset/calibration and no loop/global BA. C2W meters, explicit
reader frame IDs, SE(3) without scale fitting. These are **offline-filled full
trajectories**, not causal-online localization. Individual reports include
final-keyframe metrics, per-frame ATE and actual RPE frame pairs.

| 140 frames | Seed | ATE RMSE m | RPE translation RMSE m |
|---|---:|---:|---:|
| Learned depth | 43 | .04051981 | .01008774 |
| Learned depth | 44 | .04015502 | .01071141 |
| Learned depth | 45 | .04071680 | .00999778 |
| Rectified sensor depth | 43 | .01809517 | .01251804 |
| Rectified sensor depth | 44 | .01841811 | .01272166 |
| Rectified sensor depth | 45 | .01847596 | .01253904 |
| Learned mean | — | .04046388 | .01026565 |
| Sensor mean | — | .01832974 | .01259291 |

Mean ATE improves 54.7%, translation RPE worsens 22.7%. Rotation RPE mean
.30097→.30435 degrees. This is a tradeoff, not joint localization acceptance.

| Full 439 frames, seed43 | ATE RMSE m | RPE translation RMSE m | RPE rotation RMSE deg |
|---|---:|---:|---:|
| Learned depth | .07550671 | .00846134 | .54447788 |
| Rectified sensor depth | .02634004 | .01083657 | .54629826 |

Full-sequence ATE improves 65.1%, with translation RPE worsening. Only one
full-sequence seed was run. The old 358-frame/Flow4D numbers are not matched
controls for this experiment.

## Alternatives tested, not adopted

All below are seed43 / 140 frames; original map disabled.

| Candidate | ATE RMSE m | RPE translation RMSE m |
|---|---:|---:|
| Sensor prior, gamma_depth .1 (default .001) | .01755088 | .01157427 |
| Learned prior, force keyframe every 3 inputs | .04598100 | .00882526 |
| Sensor prior, force keyframe every 3 inputs | .02357441 | .01081379 |
| Learned depth shape, per-keyframe robust sensor scale | .01738169 | .01258325 |

Higher depth weight does not recover baseline RPE. Denser keyframes improve
local RPE but worsen ATE and increase the keyframes from 18 to 47; they do not
meet joint acceptance. The scale-only prototype also fails RPE acceptance;
its source was archived under its output and removed from production code.
No extra production mode or global hyperparameter sweep was retained for it.

## Reconstruction protocol

Compare offline fixed-final-trajectory replay, same 18 input IDs, measured RGB-D,
1050 initialization + 17×50 mapping iterations, seed43, no refinement. The
sensor method changes poses/U and corrects registered depth rectification;
this is the complete RGB-D input variant, not an isolated pose-only benefit.
Original stochastic Gaussian birth sampling is not fixed between replays.
An early matched pair gave PSNR28.927→30.196dB and raw depth L1
.049588→.039994m; these are preliminary single-seed training-view signals.
A second pair, at
`Outputs/flow4d_depth_study_{learned,sensor}_replay_20261027/bonn_balloon`,
gave the following results at the same 18 evaluation frame IDs:

| Before refinement | Masked raw PSNR dB | SSIM | Raw depth L1 m |
|---|---:|---:|---:|
| Learned-prior frontend / original depth reader | 28.79806 | .87889 | .048998 |
| Sensor-prior frontend / rectified depth reader | 30.39467 | .91216 | .040321 |

This is +1.60dB and 17.7% lower raw depth L1 in the second pair, with birth
sampling still uncontrolled. Replays inherit frontend pose/U; this mapping
comparison is not additional tracking evidence. Exposure-corrected PSNR and
expected depth are retained separately in their JSON reports.
No claim of an original Flow4D comparison, new-view quality, 3D surface accuracy
or full1500-step refinement benefit is made.

## Artifacts and reproduction

- `Outputs/depth_prior_study_20261027/summary.json`: consolidated tracking.
- `Outputs/flow4d_sensor_rectified_seed{43,44,45}_20261027/bonn_balloon/`:
  effective config, GT, video, full trajectory and `depth_study_evaluation.json`.
- `Outputs/flow4d_sensor_rectified_full_20261027/bonn_balloon/` and
  `Outputs/flow4d_learned_tracking_full_20261027/bonn_balloon/`: full controls.
- `Outputs/flow4d_sensor_scale_tracking_20261027/bonn_balloon/prototype_source/`:
  unsuccessful prototype source, preserved outside live code.

```bash
python run.py --config configs/flow_droid/flow4d_tracking_control.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_learned_control
python run.py --config configs/flow_droid/flow4d_sensor_tracking.yaml \
  --seed 43 --max-frames 140 --output Outputs/new_sensor_control
python scripts/evaluate_run.py --run-dir Outputs/new_sensor_control/bonn_balloon
# Use --max-frames -1 for the full439-input run; retain seeds separately.
```

No speed or peak-memory acceptance is claimed: runs were scheduled on multiple
GPUs, sometimes concurrently. Skipping the monocular model removes that work,
but a matched performance study is still required. Tracker-only source hashes
were not captured at each start; reports hash the retained source data, and the
shared backend replays additionally retain runtime source hashes/configs.

Final-code verification: 83/83 tests and `./scripts/activate.sh` pass. A
110-frame /14-node sensor-mode GPU lifecycle smoke writes the paired report,
finite checkpoints and requested sensor-depth caches; its archive source hashes
match the final runtime code. The review's RGB/depth alignment issue was
reproduced RED→GREEN with nonzero distortion. The minor depth-cache contract
was also reproduced and fixed: saving retains the inherited `mono_priors`
directory but records measured depth in sensor mode. No second environment,
renderer or uncertainty network was introduced.

## Next priority

Do not turn this candidate on by default. Separate causal per-frame tracking
from map-keyframe insertion, then evaluate local jitter. For the depth prior,
test geometric reliability at discontinuities/occlusions and multi-view static
consistency instead of increasing one global weight. Keep original 2D motion
uncertainty distinct from depth reliability. Backend exposure and visibility
work remains separate; do not stack FastGS/EDGS/ConeGS before isolating gains.
