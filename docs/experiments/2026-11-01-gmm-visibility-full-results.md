# Sync2: full GMM-opacity and compensated-flow validation

All six primary experiments completed their real 4500-step refinement, full
358-frame evaluation, image export, and timestamp-verified video encoding.
Neither proposed mechanism eliminated the right-side novel-view human ghost.
The accepted P0 map remains the reference; no new mechanism is enabled by default.

## Source and experiment boundaries

The complete implementation is in branch
`work/visibility-gmm-full-v2-20261101`, runtime commit
`92a19fa0ee7d30b623d2f0ff926790d13aa7fcf4`.
It contains compensated bidirectional mapper-mask correction, independent GMM
opacity parameters, reliable source-ray negative evidence, and automatic
`final_refine` integration. Optional deformation losses remain disabled.

The three flow arms were actually executed from frozen commit
`58c92467f62c0e24f52b404aa0df2169d17b8450`. Their mapper and nonrigid-evidence
implementation is retained in the unified tree; this does not mean those runs
were executed from 92a19fa. The three opacity arms actually used 92a19fa.
Project-source import audits found no mixing between these execution trees.
Each used the dedicated `flow-droid` environment and the original a77 rasterizer.

P0 is the final fixed-trajectory archive reconstruction, not a fresh online run:
`screen_pruning_archive_20261031/candidate/flow4d/flow4d_map.pt`, SHA256
`7687c50f833f8b26b39fd23d81f8d09f314002961dfe2023ceae9a2034299f25`.
It contains 8051 dynamic and 25468 static Gaussians. All comparisons below use
Sync2, seed 43, all 358 evaluation frames, and 196 retained training views.

## Opacity-only primary comparison

All three arms start from the same P0 FINAL checkpoint and append 4500 steps.
Only GMM opacity logits, amplitude, and independent opacity means/scales train.
Every original non-opacity tensor, all camera fields, offsets, and original Adam
state remain bitwise unchanged. Every arm retains all 33519 Gaussians.

The two nonzero arms use weights 1 and 10, minimum joint free-space weight 0.01,
and 16 confirmed pairs per step. Each traverses 72000 samples: all 40594 distinct
confirmed pairs across 2250 dynamic rows, followed by 31406 nonrepeated samples
from a second shuffled cycle. Their pair and positive-view sequences match.
The positive objective samples 10 views per step from all 196 training views.
Neither nontraining nor novel images provide supervision.

| Arm | Valid PSNR dB | NT162 valid PSNR dB | Full RGB PSNR dB | SSIM | LPIPS | Raw depth mm | Expected depth mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 reference | 35.6587 | 34.8240 | 29.7327 | 0.95451 | 0.07832 | 24.529 | 49.872 |
| Matched opacity control, weight 0 | 35.6958 | 34.8488 | 29.7820 | 0.95467 | 0.07806 | 24.501 | 49.803 |
| Ray negative, weight 1 | 35.5961 | 34.7821 | 29.7508 | 0.95445 | 0.07828 | 24.640 | 50.384 |
| Ray negative, weight 10 | 35.1345 | 34.3864 | 29.5960 | 0.95372 | 0.07925 | 25.417 | 52.346 |

The nonzero weights reduce valid PSNR by 0.0997 and 0.5613 dB relative to the
matched control. On the 196 training views, uncertainty-derived dynamic-candidate
PSNR falls from 33.9347 to 33.6597 and 32.4679 dB. These candidate masks are not
semantic human ground truth. The inspected source images retain the people;
the metric decline alone must not be described as the whole person disappearing.
The worst valid-PSNR regressions include the empty-background frame 313.

Manual inspection of the fixed novel views at 150, 210, and 280 confirms the
right-side ghost remains under both weights. Selected saved opacity curves
also retain substantial tails; row 18827 has no confirmed negative evidence.
Unknown, occluded, invalid-depth, and invalid/near-plane geometry stay unknown.
The ray test is a 3-sigma ellipsoid proxy, not a calibrated rasterizer density.
This experiment does not establish that all remaining error is geometric, nor
does it exclude insufficient negative coverage or an opacity/geometry tradeoff.

The first control attempt failed because learning-rate updating assumed an XYZ
optimizer group. The separate compatibility fix initializes the no-XYZ return
and has a CPU regression test. Failed evidence is retained. The eaf2154 retry
completed 4500 steps but is an extra historical control, not the matched primary
control. The matched three-arm comparison above uses 92a19fa throughout.

## Fresh-online compensated-flow comparison

Each arm consumes the complete 358-frame stream and automatically executes
4500-step final refinement. Only `nonrigid_evidence` and `bidirectional_score`
flags differ: false/false, true/false, and true/true. Frontend U learning, affine
policy, local BA, and one-way pose consumption remain unchanged; map-to-tracker
feedback, loop closure, and global BA remain disabled.

Bidirectional correction uses camera-compensated residuals, forward/backward
and RGB-D checks, and three consecutive rigid observations warped along the
actual flow before lowering a high dynamic score. Unknown observations break
that history. Existing Gaussians are not relabeled. The asynchronous available
frame can exceed the node frame; these records are not zero-delay causal data.

The table uses the same P0 source-camera trajectory for every arm. Their actual
training-ID sets are identical; the complement of their union has 162 frames.
Own offline-filled source trajectories and their evaluations are retained too.

| Arm | Valid PSNR dB | Common NT162 PSNR dB | Full RGB PSNR dB | SSIM | LPIPS | Raw depth mm | Expected depth mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flow off | 35.5590 | 34.3954 | 29.5844 | 0.95295 | 0.08016 | 24.337 | 55.721 |
| One-way promotion | 35.6274 | 34.4024 | 31.7532 | 0.95539 | 0.06310 | 24.044 | 71.215 |
| Bidirectional score | 35.5350 | 34.2912 | 30.1468 | 0.95367 | 0.07521 | 24.392 | 68.220 |

One-way promotion improves full RGB PSNR, LPIPS, and raw depth, but expected
depth worsens by 15.495 mm. Bidirectional correction also worsens expected depth
and common nontraining PSNR. All three maps still show a right-side ghost at
210 and 280. Their final dynamic/static counts are 10143/21669, 12976/21134,
and 10236/22645 respectively. These fresh maps must be compared within their
cohort rather than treated as P0 opacity-only replicas.

## Integration and verification

- CPU suite: 336 total, 297 passed, 39 skipped. Skipped GPU-dependent checks
  are not verified by the CPU run.
- Initialization: 358 frames x three cameras = 1074 render pairs; raw RGB,
  depth, opacity, and effective rotations match before/after basis cloning.
  This was measured at 508e1b5. Later audit, no-XYZ LR, and sampling commits do
  not alter the forward formula; the measured commit is not relabeled as 92a.
- Full opacity sampling: native gradients and objective journals audited for
  all 72000 samples per arm, including zero contributions. This is not a proof
  of native per-parameter equality to a single large batched graph.
- Automatic source-evidence path: native GPU1 test at 92a19fa recomputes all
  196 visibility/background/ray views from the live P0 map, then takes one real
  16-pair optimization step. All 40594 pair keys, pixel masks, and weights match
  the prepared cache; 196 background masks match; all frozen fields pass.
  Its 426.63 seconds and one optimization step are recorded separately. It is
  not a seventh 4500-step arm or a full fresh-online combined-mechanism run.
- P0 final, P0 before-refine, original rasterizer, and paper PDF protection
  hashes still match. The accepted paper and maps were not replaced.

The unified tree has not run both new mechanisms together from a fresh online
stream. No combined claim is made because neither individual mechanism passed
the present ghost-removal acceptance. This is one sequence and one seed.

## Reproduction and artifacts

From the unified tree, use the dedicated conda environment and original native
rasterizer. Fresh-online arm configs are
`configs/flow_droid/flow_bidirectional_20261101/{baseline,oneway,bidirectional}.yaml`:

```bash
python run.py --config configs/flow_droid/flow_bidirectional_20261101/bidirectional.yaml \
  --seed 43 --max-frames 358 --output <new-output>
```

The P0 append harness is `scripts/refine_opacity_tail.py`. Supply the immutable
P0 checkpoint, new output directory, and confirmed cache for nonzero weights:

```bash
python scripts/refine_opacity_tail.py --checkpoint <P0-final> \
  --output <new-output> --evidence <pairs.pt> --weight 1 \
  --min-free-weight 0.01 --ray-samples 16 --iterations 4500 --seed 43 --device cuda:0
```

These are reproduction commands for experimental variants, not recommended
production defaults. The ordinary mapper automatically calls `final_refine`;
enabling `mapping.flow4d.refine_opacity_only` and a positive
`refine_opacity_ray_weight` without `refine_opacity_ray_evidence_path` uses the
current-map evidence path. The opacity-specific checkpoint schema prevents an
older loader silently ignoring the new basis and rejects stale-optimizer resume.

Artifact root:
`/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/`.

- `visibility_gmm_full_20261101/`: numeric results, protected-asset hashes,
  independent initialization/freeze audits, scientific PNG/PDF/SVG plots,
  result page, and `automatic_final_refine_native/audit.json`.
- `opacity_tail_20261101/`: primary `full/` runs, `post/` full metrics and three
  358-frame videos per arm, evidence and sampling audits, plus
  `comparison/novel_comparison.mp4` (four columns, 358 frames, zero PTS error).
- `flow_bidirectional_20261101/`: three fresh runs, own/common source metrics,
  four 358-frame videos per arm, evidence panels and common-NT comparison.

All novel/far images have no reference ground truth. The selected figures are
inspection aids; full-frame metrics and complete videos are retained separately.
