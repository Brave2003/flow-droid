# Online mask-source study (2026-11-11)

This folder documents the independently tracked TUM mask-source experiment behind the
manuscript table of mask sources. It is an **archive of the executed pipeline**, not a
one-command reproduction package.

## What was run

Six TUM sequences (`sitting_static`, `sitting_rpy`, `sitting_xyz`, `walking_static`,
`walking_rpy`, `walking_xyz`) were trained twice, once with `mask_source=none` and once
with `mask_source=yolo`, for 12 independent runs. A current-code U-only run and the
archived support-enabled system run provide the other two arms.

Mapping masks are the only changing input; tracking configuration is shared. The mapping
mask is consumed only by the mapper, so the mask arms exercise the same tracker.

## Provenance

| Item | Value |
|---|---|
| Source snapshot | `online-mask-independent-20261111/source/` on the execution host |
| Base revision | `b5bc2b07ad53e655662cb9fdb9012c6a942f4e10` |
| Source manifest SHA-256 | `01baf49cedbae45f0dd5b2eeac491203ef58d308fb26576acc55d29cf6957a9b` |
| Driver SHA-256 | `bd7305f7db6bac1afc069acb090d71def268b0895c3635be52ce95e4952b0d06` |
| Mask preparation SHA-256 | `1a9fdf2fa33f3f4616e6e0abbd37b30378563c007ab7e4a323663a7cd073eef0` |
| YOLO weights SHA-256 | `d7803f5946df2897c1746658bdc46c61c2de1a740ce740804f7099c8abbe660e` |
| Ultralytics | `8.3.237` |
| Result summary | `baseline-eval/results-online-mask-independent-tum-20261111.json` |
| Independent U-only summary | `baseline-eval/results-online-uonly-tum-20261111.json` |
| Audit | `baseline-eval/online-mask-independent-audit-20261111.json` |

## Files here

- `driver.py` — the campaign driver, copied verbatim from the execution archive. It
  generates per-scene configurations, runs training and evaluation, and computes
  common-reference SE(3) ATE. Absolute paths refer to the execution host and must be
  adjusted before reuse.
- `../../scripts/prepare_online_yolo_masks.py` — the mask-preparation script referenced
  by the driver. Copied from the same snapshot; its SHA-256 matches the manifest entry.

## Pipeline as executed

1. `driver.py prepare` copies each scene's control configuration, sets
   `mask_source` (`none`/`yolo`), disables nonrigid evidence and temporal support, and
   fixes the seed and frame range.
2. For the YOLO arm, `scripts/prepare_online_yolo_masks.py` writes one `.npz` mask per
   reader frame and a manifest with weights and version hashes; the driver verifies frame
   coverage before training.
3. Each arm is trained with `run.py` and evaluated with
   `scripts/evaluate_full_sequence.py` on all input frames.
4. The driver verifies the run's own ground truth against the control reference, checks
   complete trajectory coverage, recomputes ATE with `metrics.ate_se3`, and writes
   `result.json` per job.

## Status

The branch containing this folder is a code snapshot with the executed mask-preparation
script and driver archive. Third-party weights, datasets and the live-run directories are
not included.
