# Restored GMM baseline, 2026-10-31

The default suite uses GMM, `screen_radius_pruning: false`, no prebirth pose
optimization and automatic 4,500-step final refinement. The explicit Sync2
profile is `configs/flow_droid/restored_gmm_20261031/bonn_synchronous2.yaml`.
It has the same Flow4D options as the measured screen-off archive run. A normal
run still uses `run.py`, performs fresh online tracking and mapping, and then
runs final refinement automatically:

```bash
python run.py \
  --config configs/flow_droid/restored_gmm_20261031/bonn_synchronous2.yaml \
  --seed 43 --max-frames 358 --output ./Outputs/restored_gmm_native
```

The legacy `temporal_pose_20261031` four-arm comparison and
`gmm_relative_pose_20261031` three-arm comparison explicitly retain screen
pruning, preserving their prior control settings. The screen-pruning control
and candidate profiles explicitly select their respective settings. The
implementation-level fallback remains unchanged; these defaults are set in
the suite configurations.

## Frozen evidence

The selected result is the completed **offline fixed-final-archive** Sync2 map,
not the output of the native command above. It reuses all 196 ordered RGB,
corrected-depth, U-derived motion-mask, intrinsics and final source-pose camera
records from the historical GMM0 checkpoint. It starts a fresh GMM map and
optimizer, uses seed 43, 1,050/50 mapping iterations and automatically performs
4,500 final-refinement iterations. It does not load the archived Gaussian
parameters, optimizer or exposures. There are no source-pose revisions in this
replay. The pre-existing 358-frame source trajectory supplies the common
rendering cameras for the full-sequence evaluation.

| Support | Valid-depth / positive-RGB PSNR | Full-image PSNR |
| --- | ---: | ---: |
| All 358 frames | 35.6587 dB | 29.7327 dB |
| 162 nontraining frames | 34.8240 dB | 29.0717 dB |

These are arithmetic means of per-frame PSNR, not PSNR from pooled pixels.
The 196 training nodes and 162 nontraining frames form the 358-frame set. The
final map contains 25,468 static and 8,051 dynamic Gaussians. Dynamic/static
masks denote uncertainty-based candidates, not semantic labels. Full-sequence
SSIM is 0.95451, LPIPS is 0.07832, and raw/expected-depth MAE is
0.02453/0.04987 m.

The historical result on the same full source trajectory and evaluator was
35.5380 dB over 358 valid supports and 34.4029 dB over the 162 nontraining
supports. The screen-off archive result reaches that range. Since it uses final
archived inputs, it is not a fresh causal online run or evidence of a tracking
improvement. The screen-on and screen-off runs also differed at their first
frame, so their full quality difference is not a strict per-Gaussian causal
decomposition. The independent 07a native restoration is a separate run; its
results are not assigned to this baseline.

## Reproduction and integrity

[`restored-gmm-20261031.lock.json`](restored-gmm-20261031.lock.json) records
exact source, archive, map, trajectory, evaluator, result and durable artifact
hashes. The artifact root on this machine is:

```text
/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/screen_pruning_archive_20261031
```

The source bundle contains complete history and the measured source commit
`5be4a908f3bdd686155babf7965b9b297ccc1da6`. The original adapter and protocol
are retained under `provenance/snapshot_screen_off_358_verified/`; the adapter
invokes the existing `Flow4DBackend.step` and the same backend's
`Flow4DMapper.final_refine`, rather than a second mapping implementation. Its
own hash and the other reproduction files are pinned in the lock. The recorded
commands, resource supervision, configuration, source/native environment and
per-frame metrics are in the artifact root. The input archive must match SHA256
`92ae866a6384539cbf1671f3c4f440476b41ea5523b422996cf2e49b85865787` and the
final map matches `7687c50f833f8b26b39fd23d81f8d09f314002961dfe2023ceae9a2034299f25`.

To repeat the exact archive protocol, prepare an isolated worktree at the
measured source commit, with the original datasets, RAFT weights and native
extensions available. Copy the pinned `archive_adapter.py` into that worktree
at `review_artifacts/screen_archive_20261031/archive_adapter.py`; its root and
HEAD checks depend on that location. On an authorized GPU with adequate memory,
run the following from the worktree root using the dedicated `flow-droid`
environment, with `CUDA_VISIBLE_DEVICES` set to the chosen physical GPU:

```bash
python -B review_artifacts/screen_archive_20261031/archive_adapter.py \
  --arm candidate --output ./Outputs/reproduced_screen_off_archive
python -B scripts/evaluate_full_sequence.py \
  --checkpoint ./Outputs/reproduced_screen_off_archive/flow4d/flow4d_map.pt \
  --source-run /home/zhaoyong/code/Flow-Droid/DROID-W/Outputs/suite_appearance_direct_gpu1_next_synchronous2/bonn_synchronous2 \
  --output ./Outputs/reproduced_screen_off_evaluation --device cuda:0 \
  --pose-source source
```

The adapter refuses to overwrite an existing output. The original supervised
run and evaluation records should be consulted for exact environment and GPU
resource details. Evaluate results only after the run and finite-state checks
complete; ground truth is used by the native dataset reader for timestamp
association/evaluation, not for optimizing this map or choosing its parameters.
