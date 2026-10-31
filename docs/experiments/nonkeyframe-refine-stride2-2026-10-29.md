# Non-keyframe refinement ablation — 2026-10-29

This fixed-map ablation tests whether delayed non-keyframe observations must
participate in final Flow4D refinement. Both arms use the same stride-two
mapping checkpoint; the only difference is the refinement view set. The
all-view arm samples all 243 saved mapping nodes (53 keyframes and 190 delayed
additional observations). The keyframe-only arm samples only the 53 keyframes.
Both use seed 43, 1,500 refinement iterations, ten views per iteration, the
same source trajectory, and the same all439 evaluator.

The checkpoint uses `configs/flow_droid/ablation_stride2_budget.yaml`: Bonn
balloon, all 439 input frames, corrected metric-depth prior, sparse flow,
low-memory mode, isotropy 1, 3/1 view/history, 1,050 initialization updates,
50 mapping updates, and `observation_stride: 2`. Mapping did not change
between the two refinement forks. This is a refinement-view ablation, not
evidence for changing the online node schedule.

## Complete 439-frame results

The primary metric is Flow4DGS-compatible valid RGB-D PSNR: positive RGB
channels intersected with valid measured depth, averaged over all 439 frames.
Full-image PSNR is a boundary diagnostic. Depth values are mean absolute errors
in meters; lower is better.

| Refinement view set | Valid PSNR | Full-image PSNR | SSIM | Raw depth L1 | Expected depth L1 | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| Mapping checkpoint, before refine | 29.9753 | 27.0687 | 0.8950 | 0.038711 | 0.041778 | 0.1683 |
| Keyframes only (53) | 29.4587 | 26.6851 | 0.8981 | 0.039063 | 0.046444 | 0.1515 |
| All nodes (53 + 190 delayed) | **32.4674** | **28.4980** | **0.9260** | **0.033207** | **0.039282** | **0.1294** |

Relative to the same pre-refinement checkpoint, all-node refinement improves
valid PSNR by `+2.4921 dB`, full-image PSNR by `+1.4293 dB`, raw depth by
`5.505 mm`, and expected depth by `2.496 mm`. Keyframe-only refinement lowers
valid PSNR by `0.5166 dB` and worsens expected depth by `4.666 mm`.

The paired all439 difference isolates the delayed observations: all-node
refinement is `+3.0087 dB` valid PSNR, `+1.8130 dB` full-image PSNR,
`+0.02788` SSIM, `5.856 mm` better raw depth, and `7.162 mm` better expected
depth than keyframe-only. The common nontraining subset has 196 frames (439
minus the 243-node training union): all-node refinement is `+2.2686 dB` valid
PSNR, `+0.9825 dB` full-image PSNR, `+0.02285` SSIM, `5.373 mm` better raw
depth, and `6.691 mm` better expected depth than keyframe-only. The result is
not explained by evaluating only training views.

## Work and coverage

Both forks execute 15,000 view samples and 30,000 RGB-D renders. The all-node
fork samples all 243 nodes; the keyframe-only fork samples all 53 keyframes.
All-node refinement takes 482.3 s with a 1.903 GB PyTorch peak and makes 484
flow-network calls; keyframe-only takes 467.0 s, 1.907 GB peak and 104 flow
calls. The extra delayed views add about 15 s in this run and more flow calls,
while GPU memory remains effectively unchanged. Artifacts are retained under:

- `Outputs/ablation_stride2_budget/refine_full_views_gpu3_env`
- `Outputs/ablation_stride2_budget/refine_keyframes_only_gpu3_env`
- `Outputs/ablation_stride2_budget/eval/full_views_gpu3_env/metrics.json`
- `Outputs/ablation_stride2_budget/eval/keyframes_only_gpu3_env/metrics.json`

The mapping checkpoint hash is
`22ce5e2c21bb24009b98f242ba56d5b362d1463d8628666deec3694bbc526726`; the
effective mapping configuration hash is
`abb227f893e67397e689327cbcb57ea24a5e30d1db3ceed89322308ea19783b5`.

## Context against other retained runs

The `32.4674 dB` all-node value is the highest valid-PSNR mean among the
retained all439 reports searched in this worktree. The closest retained result
is the separate U-evidence post-refinement arm at `32.4617 dB`, a difference of
only `0.0057 dB`. They are not an equal-cost pair: this stride-two checkpoint
has 243 mapping nodes, while that U arm has 170 stride-three nodes. The
stride-two result has higher full-image PSNR (`28.4980` vs `28.2647 dB`), SSIM
(`0.9260` vs `0.9240`) and lower expected-depth error (`0.039282` vs
`0.041535 m`), while the U arm is marginally better in raw depth (`0.033171`
vs `0.033207 m`) and LPIPS (`0.1288` vs `0.1294`). Therefore this is the best
observed run and the best evidence for retaining non-keyframe refinement, not
a matched claim that stride-two is universally superior.

## Refinement-budget and isotropy sweep

Using the same checkpoint and all 243 refinement nodes, a follow-up sweep
changed only the refinement budget or geometry regularizer:

| Refinement | Valid PSNR | Full-image PSNR | SSIM | Raw depth L1 | Expected depth L1 | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| 1500, isotropy 1 | 32.4674 | 28.4980 | 0.9260 | 0.033207 | 0.039282 | 0.1294 |
| 3000, isotropy 1 | 32.9033 | 29.0751 | 0.9293 | 0.031629 | 0.040832 | 0.1187 |
| 3000, isotropy 0 | 32.9088 | 29.0434 | 0.9298 | 0.031346 | 0.040326 | 0.1178 |
| 4500, isotropy 1 | 33.1066 | 29.4673 | 0.9309 | 0.030574 | 0.043514 | 0.1114 |
| **4500, isotropy 0** | **33.1867** | **29.5800** | **0.9318** | **0.030178** | 0.042088 | **0.1094** |
| 3000, isotropy 10 | 32.4871 | 28.7516 | 0.9267 | 0.033025 | 0.043599 | 0.1245 |
| 3000, expected-depth geometry | 32.8620 | 28.9279 | 0.9291 | 0.058873 | **0.031682** | 0.1200 |

The 4,500-step, isotropy-zero fork is the current appearance leader and also
improves raw depth and LPIPS. Its expected-depth error is 2.806 mm worse than
the 1,500-step baseline, so it is not a geometry-unambiguous improvement. The
3,000-step, isotropy-zero fork is the better balanced appearance/raw-depth
point, while expected-depth geometry at 3,000 steps is the expected-depth
leader but severely worsens raw depth. Isotropy 10 is clearly worse than 0 or
1 for appearance and nontraining PSNR on this checkpoint.

The 4,500-step forks use 90,000 RGB-D renders and 22,402 flow renders; their
peak PyTorch memory is 1.90 GB for isotropy 1 and 2.03 GB for isotropy 0.
These are fixed-map refinement results: poses and the online mapper are
unchanged. They establish a compute/geometry tradeoff, not a final default
until the expected-depth requirement is selected.

## Conclusion

Non-keyframe observations must remain in the refinement sampling pool. The
keyframe-only result is a negative control: it cannot recover intermediate
time states and degrades both appearance and expected geometry even with the
same optimization budget. Keep the default all-view refinement behavior; do
not promote a keyframe-only shortcut. This evidence does not justify adding
more observations or changing the frontend trajectory.
