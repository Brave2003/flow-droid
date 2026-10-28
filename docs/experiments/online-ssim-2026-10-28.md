# Online SSIM supervision — 2026-10-28

**Subsequent user decision:** Exclude online SSIM from the active optimization
plan. Retain this report/configuration as historical reproducibility evidence.
Future method comparisons use online weight0; original final-refinement SSIM
remains unchanged. No new experiment is run during the user's runtime pause.

## Mechanism and protocol

User requested SSIM in mapping. The source online RGB-D objective uses RGB L1
and depth L1; source final refinement already uses L1 plus DSSIM. Existing
`online_dssim_weight` supplies an **auxiliary** `(1-SSIM)` term, after the
trained exposure transform and RGB/static support mask:

`L_rgbd = alpha*L1_rgb + (1-alpha)*L1_depth + alpha*w*(1-SSIM)`.

Flow/mask/isotropy terms remain unchanged. This is additive, not a convex
replacement of L1. Initialization also receives the auxiliary term. Direct
depth weight is unchanged, but shared Gaussian geometry/opacity can move under
the stronger RGB objective. Zero weight preserves the source objective.

The earlier weight.2 sparse-node pilot improved RGB/SSIM but worsened depth and
memory (`joint-target-2026-10-28.md`), so it was not made default. This new trial
tests.05 on the actual delayed online pipeline: same140 inputs, seed43,
63 map times/50 steps per later node, init1050, original DROID frontend/U,
measured depth, sampling seed and memory/view settings. It changes only the
mapping loss option, with final refinement initially disabled in both saved
pre-refinement comparisons. Independent runs are not bitwise equal-start
Gaussian/topology trials; source hashes/configs and actual trajectory are retained.

Artifacts: `Outputs/delayed_ssim005_gpu23_20261028`; control:
`Outputs/delayed_online_gpu23_20261028`. Common60 non-training input IDs include139
and are frozen from the union of native/online training nodes. Own estimated
final cameras, shared rectified reference depth, raw/observed RGB and no
evaluation-time fitting. No GT enters optimization. Control and trial have
the same original keyframe/additional-time schedule. Only physical2/3 are used,
with aggregate50% card occupancy guards; launcher exits0 without a threshold stop.

## Before refinement

| Online weight | Masked observed PSNR dB | Full observed PSNR dB | SSIM | Raw depth m | Expected depth m |
|---|---:|---:|---:|---:|---:|
|0|28.200|26.005|.87564|.04919|.05202|
|.05|28.653|26.391|.88552|.05122|.05397|

Mapping time203.79→218.18s (+7.1%); Gaussians25,411→26,440; mapper Torch
peak474→621MiB (+31%). Both depth errors worsen about4%, despite higher RGB
quality. Total no-refinement trial wall271.78s includes frontend/evaluation;
do not compare it with the control's591.15s including1500 refinement steps.
Frontend ATE .04051879m, translation RPE .01008914m remains at the clean
DROID control level; tiny differences are not a localization improvement.

Both parent maps are subsequently forked through the same source refinement
objective,1500 steps/10 views, seed43 and isotropy1. Online DSSIM is not evaluated
by that refinement routine; this tests the effect of the different mapped
starting states. Final comparison, view-list check and selection follow below.

## Reproduction

Use `configs/flow_droid/delayed_ssim005.yaml`, then the existing
`refine_flow4d.py --view-limit 10 --isotropic-weight 1` on its `before_refine.pt`.
The configuration keeps the original default weight0 untouched. Real CUDA
regressions already cover support masks and unchanged direct depth gradients;
the full136-test/activation verification is recorded in the online integration
report. Photo quality alone is not enough to promote this option for geometry.

## Final controlled refinement result

Both1500-step/10-view refinement forks finish successfully. All1500 sampled
view lists are exactly identical. Same refinement loss and isotropy1; mapped
initial states differ because of the online objective. Final raw/observed RGB
coincide. Neither exposure nor camera is fitted during evaluation.

| Mapped parent | Final masked PSNR dB | Full PSNR dB | SSIM | Raw depth m | Expected depth m |
|---|---:|---:|---:|---:|---:|
| Online weight0 |29.728|27.739|.90534|.04515|.06040|
| Online weight.05 |29.747|27.782|.90626|.04407|.05584|
| Actual native Flow4D reference |29.013|26.537|.91207|.04365|.08830|

After refinement the extra RGB gain shrinks to.019dB, insufficient for a
robust superiority claim over the zero-weight candidate from one seed. Raw
and expected depth improve2.4%/7.5% over that candidate, despite the
pre-refinement depth regression. Relative to native Flow4D the complete
candidate has higher PSNR and lower expected-depth error, but SSIM remains
lower and raw depth about1% higher. Independent surface/dynamic GT is absent.

Trial final-refinement wall344.50s including evaluation, Torch peak1303MiB;
the no-online-SSIM parent fork335.49s/1270MiB. There is no claim that SSIM
reduces compute. The monitor records successful exits with sampled occupancy
below50% on physical2/3; no other GPU is used. Artifacts include
`refinement_contract.json`, both stage reports/checkpoints, full configs,
per-frame render/trajectory metrics and card occupancy logs.

**Decision:** Keep the .05 profile optional. It demonstrably improves this
pilot's pre-refinement RGB/SSIM at modest additional wall cost, but needs
geometry monitoring and repeated/independent-sequence validation. Source
default remains0. Final refinement already supplies structural supervision;
do not advertise the online term as a substantial final-PSNR improvement.
