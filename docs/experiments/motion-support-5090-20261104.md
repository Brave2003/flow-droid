# Motion support: 5090 full-sequence results

## Scope and provenance

These are reconstruction results, not evidence of improved camera-pose accuracy.
The motion-support source is `b5bc2b0` (`work/sitting-motion-20261103`), based on
`main` at `3b71ee2`. The package enables both
`mapping.flow4d.nonrigid_evidence` and `mapping.flow4d.temporal_motion_support`.
The reported runs use seed 43, native sequence readers, all input frames,
1050 initial iterations, 50 online iterations and automatic 4500-iteration
final refinement (final isotropic weight 0). Training and full-frame evaluation
returned zero for all 15 scenes. Nine BONN scenes and both TUM static scenes
were freshly run on the 5090; the other four TUM scenes are verified 5090
runs reused after checking their source, configuration, frames and receipts.

PSNR values are means over frames in dB, evaluated using each run's own estimated
camera trajectory. `valid` is the valid-depth masked image metric; `full` is
the full-frame metric. These are not necessarily comparable to metrics using
another frame selection, camera trajectory, or mask.

## BONN

| Sequence | Frames | All-frame valid PSNR | All-frame full PSNR |
|---|---:|---:|---:|
| balloon | 439 | 33.560 | 29.418 |
| balloon2 | 469 | 32.347 | 29.361 |
| person_tracking | 580 | 33.100 | 28.703 |
| person_tracking2 | 567 | 32.934 | 29.122 |
| placing_nonobstructing_box | 721 | 33.128 | 28.869 |
| placing_nonobstructing_box2 | 677 | 33.934 | 29.190 |
| placing_nonobstructing_box3 | 662 | 33.804 | 29.099 |
| synchronous | 332 | 29.604 | 28.939 |
| synchronous2 | 358 | 35.438 | 31.471 |

Only Sync and Sync2 have available accepted-baseline receipts and frame-level
metrics on the 5090. Their common nontraining frames exclude frames used for
training by either arm:

| Sequence | Common frames | Baseline valid PSNR | Motion valid PSNR | Change |
|---|---:|---:|---:|---:|
| synchronous | 145 | 27.850 | 27.561 | -0.289 |
| synchronous2 | 162 | 34.337 | 33.971 | -0.366 |

Sync also has lower SSIM, worse LPIPS and worse expected-depth L1; Sync2 has
slightly lower SSIM but better LPIPS and expected-depth L1. Each arm uses its
own estimated trajectory, so the difference cannot be attributed solely to
the reconstruction module. The other seven BONN accepted baselines are not
available on the 5090; do not describe candidate-only scores as improvements.

## TUM RGB-D

| Sequence | Frames | All-frame valid PSNR | All-frame full PSNR | Own nontraining valid PSNR |
|---|---:|---:|---:|---:|
| sitting_static | 705 | 31.6386 | 30.0469 | 29.2349 |
| sitting_rpy | 819 | 30.2618 | 28.6635 | 27.3701 |
| sitting_xyz | 1260 | 29.9443 | 28.8567 | 27.8795 |
| walking_static | 742 | 30.6375 | 28.7212 | 28.3514 |
| walking_rpy | 908 | 29.4839 | 27.8442 | 25.5159 |
| walking_xyz | 858 | 29.4248 | 28.0418 | 25.9673 |

Five TUM scenes have baseline comparisons in the TUM summary. The accepted
`walking_static` baseline's frame-level metrics and trajectory were not
available on the 5090, so its paired comparison is unavailable. The candidate's
own nontraining frames are not necessarily the common nontraining frames.

## Detailed receipts

The machine-readable ledgers, per-frame metrics, return codes, frame IDs,
configuration and source provenance are retained on the 5090 under
`~/code/Flow-Droid-live-runs/brave/motion-15-5090-rerun-20261104/`:

- `bonn/bonn-metrics-ledger.json` and `bonn/bonn-metrics-ledger-zh.txt`;
- `tum/tum_5090_summary.json`, `tum/static_ledger.json` and `tum/reuse_audit.json`.

These large run artifacts are not included in Git. Full paired comparisons,
controlled common-camera evaluation, multi-seed experiments and broader
baselines remain future work; no universal improvement or state-of-the-art
claim is supported by this record.

## Evidence-only study

The `scripts/motion_evidence_queue.py` queues the missing BONN evidence-only arms,
using each successful full-package run's effective configuration with only
temporal motion support disabled and an isolated output path. Existing
completed arms are not repeated. Full-frame evaluation, return codes, source
and configuration hashes, and GPU admission records are retained under
`~/code/Flow-Droid-live-runs/brave/motion-evidence-study-20261104/`.
Each GPU's admission requires the measured scene peak plus 4096 MiB; GPU 2
permits only its pre-existing policy process. Each arm uses its own trajectory.
`scripts/motion_evidence_collect.py` checks B/C configurations and aggregates
the common nontraining frames after both arms complete. Availability of an
accepted baseline and data provenance must be checked independently; do not
treat B/C-only results as a three-arm comparison.
The scope was restricted to BONN after launch. Two in-flight TUM arms were
cancelled by request; their real cancellation receipts remain in the output
directory. Unstarted TUM arms were blocked and existing results retained.
