# Map feedback and final BA follow-up — 2026-10-29

This is an isolated, opt-in follow-up to the fused reliability 2×2. It tests
whether final global BA can help the existing U-evidence plus dynamic-view
scheduler arm. The run uses Bonn balloon, all 439 input frames, seed 43,
sampling seed 43, the registered-sensor/Metric3D hybrid prior, sparse flow,
low-memory mode, 3/1 view/history, stride-three delayed observations, 1,050
initialization updates, 50 mapping updates, 170 training nodes, and 1,500
own-map refinement steps. It keeps the frontend one-way: `pose_feedback` is
false. Final BA is enabled with metric-depth regularization preserved and map
refinement deferred until after BA.

The exact candidate configuration is
`configs/flow_droid/fused_reliability_global_ba_metric_u_scheduler_full439.yaml`.
The run output is
`Outputs/fused_reliability_global_ba_metric_u_scheduler_full439/bonn_balloon`.
The no-BA twin is configured in
`configs/flow_droid/fused_reliability_u_scheduler_deferred_no_ba_full439.yaml`
and completed in
`Outputs/fused_reliability_u_scheduler_deferred_no_ba_full439_retry/bonn_balloon`.

## Complete-439 reconstruction

The primary metric is Flow4DGS-compatible valid RGB-D PSNR: positive RGB
channels intersected with `depth > 0`, averaged over the 439 per-frame scores.
The candidate uses the final checkpoint and the saved source/frontend trajectory.
The `map` row replaces only the 170 training-node poses with map-camera poses;
its 269 nontraining frames remain source poses, so it is a diagnostic rather
than a second complete trajectory protocol.

| Candidate checkpoint / pose source | Valid PSNR (dB) | SSIM | Raw depth L1 (m) | Expected depth L1 (m) | LPIPS |
|---|---:|---:|---:|---:|---:|
| Final, source trajectory, all439 | 32.2765 | 0.923592 | 0.033091 | 0.043290 | 0.129640 |
| Final, map-node diagnostic, all439 | 32.3434 | 0.923952 | 0.033041 | 0.043240 | 0.129479 |
| Final, source trajectory, 269 nontraining | 31.0195 | 0.914937 | 0.034507 | 0.044679 | 0.138797 |
| Exact no-BA twin, source trajectory, all439 | 32.3584 | 0.923277 | 0.033484 | 0.042441 | 0.128494 |
| Exact no-BA twin, map-node diagnostic, all439 | 32.3840 | 0.923399 | 0.033468 | 0.042422 | 0.128444 |
| Exact no-BA twin, source trajectory, 269 nontraining | 31.1369 | 0.914808 | 0.034900 | 0.043718 | 0.136961 |

Against the earlier U+scheduler arm (`both-post`), which is 32.1165 dB valid
PSNR, 0.922929 SSIM, 0.033718 m raw-depth L1 and 0.041496 m expected-depth
L1, the candidate is +0.1600 dB in valid PSNR and +0.000663 SSIM, but expected
depth is 0.001794 m worse. The source all439 evaluation is in
`all439_eval_source/metrics.json`; the map diagnostic is in
`all439_eval_map/metrics.json`. The older arm is in
`Outputs/fused_reliability_20261029/eval/both-post/metrics.json`.

The exact no-BA twin is the causal comparison for the final BA switch: it keeps
the same U/scheduler, deferred-refinement path, metric-depth setting, 1,500
refinement steps, node list and declared mapping budget. Relative to this twin,
final BA decreases valid PSNR by 0.0819 dB and full-image PSNR by 0.1310 dB;
SSIM increases by 0.000315, raw-depth L1 improves by 0.393 mm, and expected
depth worsens by 0.849 mm. LPIPS worsens by 0.001146. The no-BA all439
evaluation is in
`Outputs/fused_reliability_u_scheduler_deferred_no_ba_full439_retry/all439_eval_source/metrics.json`.
Its map-node diagnostic is in
`Outputs/fused_reliability_u_scheduler_deferred_no_ba_full439_retry/all439_eval_map/metrics.json`.
The BA map diagnostic is 0.0407 dB below the no-BA map diagnostic; the
nontraining rows are identical because map-pose replacement only affects
training nodes.

The candidate's all439 rendering of `before_refine.pt` is only a diagnostic:
the checkpoint is captured before the deferred map refinement, while the
retained source trajectory is captured after final BA. It must not be treated
as a matched pre/post BA comparison. Its valid PSNR is 21.4738 dB under that
diagnostic render. The map-owned keyframe metrics improve from 22.9253 to
34.4381 dB across the saved before/after refinement reports, but those reports
contain 53 map keyframes and are not all439 evidence.

## Strict tracking comparison

The standardized tracking result is `paired_evaluation.json`: saved source/
frontend poses, 53 final keyframes or 439 offline-filled frames, SE(3)
alignment, and no scale fitting. The legacy `traj/metrics_kf_traj.txt` number
is a different diagnostic evaluator and is not used for the conclusion.

| Arm | Keyframe ATE (mm) | Keyframe translation RPE (mm) | Keyframe rotation RPE (deg) | Offline-filled ATE (mm) | Offline translation RPE (mm) |
|---|---:|---:|---:|---:|---:|
| Earlier U+scheduler | 26.509 | 18.547 | 0.4473 | 25.991 | 10.613 |
| BA + U+scheduler candidate | 26.872 | 20.914 | 0.4767 | 25.859 | 11.737 |
| Exact no-BA twin | 26.510 | 18.547 | 0.4473 | 25.992 | 10.612 |

Thus final BA does not demonstrate a keyframe localization gain in the strict
protocol: keyframe ATE increases 0.362 mm and translation RPE increases 2.366
mm relative to the exact twin. Offline ATE decreases 0.133 mm, while offline
translation RPE increases 1.125 mm. The candidate's 53 mm legacy text and the
strict 26.9 mm value are not contradictory improvements; they are different
alignment and trajectory reports.

## Interpretation

The exact comparison rejects final BA as the default for this arm. It loses
0.0819 dB valid PSNR and worsens keyframe ATE/RPE, despite a small raw-depth
improvement and a negligible SSIM increase. The small offline ATE decrease is
accompanied by worse translation RPE and does not establish a tracking gain.
Map-to-tracker feedback remains unpromoted; the candidate used no feedback.

## Online map-feedback failure

An isolated full439 run with `pose_feedback: true` and `pose_window: 3` was
started on physical GPU1 in
`Outputs/fused_reliability_pose_feedback_full439_gpu1`. It repeatedly stopped
after the frame-83 mapping record: the mapper child disappeared while the
tracker remained alive, with no Python traceback and only about 3.5 GiB
resident for the parent CUDA process. The same failure point had appeared in a
previous full run on GPU3; a 100-frame smoke can still complete. This is a
runtime stability failure, not a quality result, so no full439 feedback metric
is reported and the mechanism remains disabled.

Reproduction command for the candidate:

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=../thirdparty/lietorch \
conda run -n flow4d-droidw python -u run.py \
  --config configs/flow_droid/fused_reliability_global_ba_metric_u_scheduler_full439.yaml \
  --max-frames 439 \
  --output Outputs/fused_reliability_global_ba_metric_u_scheduler_full439
```

Candidate config SHA-256 is
`7d435f653a9bbb86c032831baf20e0c7cec7199281580a96096f23e95fd93ba8`;
the final checkpoint SHA-256 is
`ebde3753730b4a69cafcb839ed9c4e88c0716cecbe283215a006b96e6871bdd3`;
the source trajectory SHA-256 is
`291f4c997e06eed49a97480a468ec65988afe7668c76a68e2f342df7aea412de`.

The no-BA retry config SHA-256 is
`cc23b95437a1656717d303081d6c7437d405198c222ab8fe340bceae7f75d586`;
its final checkpoint SHA-256 is
`2e2dbd999c2a80a85c7b0f9bb0d640a3180e3f26985a7cf5f709d730a487201e`;
its source trajectory SHA-256 is
`d69403d3b9b5ec97da12403d4ae85a44fb7e9d1e162bb734b010340309713e3e`.

## Refinement view-set control

The deferred-refinement BA comparison above keeps the normal all-view
refinement behavior. A separate fixed-map stride-two control tested whether
delayed non-keyframe observations can be removed from that stage. The same
243-node checkpoint was refined for 1,500 steps with all 243 nodes (53
keyframes plus 190 delayed observations) or with the 53 keyframes only.

| Refinement view set | Valid PSNR all439 | Full-image PSNR | Expected depth L1 |
|---|---:|---:|---:|
| Before refinement | 29.9753 dB | 27.0687 dB | 0.041778 m |
| Keyframes only | 29.4587 dB | 26.6851 dB | 0.046444 m |
| All saved nodes | 32.4674 dB | 28.4980 dB | 0.039282 m |

The all-node fork is 3.0087 dB valid PSNR and 7.162 mm expected-depth L1
better than keyframe-only on all439; on the 196 common nontraining frames the
margin is 2.2686 dB and 6.691 mm. Both forks use the same 30,000 RGB-D renders
and have essentially identical peak PyTorch memory (1.903 versus 1.907 GB),
while all-node refinement takes 482.3 s versus 467.0 s and makes 484 versus
104 flow-network calls. This confirms that delayed observations must remain in
the refinement sampling pool. Full data and artifacts are recorded in
`docs/experiments/nonkeyframe-refine-stride2-2026-10-29.md`.
