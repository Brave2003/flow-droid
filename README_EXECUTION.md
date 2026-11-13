# Flow-Droid execution guide

Start with [README.md](README.md) for dependencies, pretrained models, and the local dataset override. Run commands from the repository root. This guide describes the uncertainty + Motion Support path; archived experiment records describe their own historical configurations.

## Configuration ownership

| Setting | Role |
|---|---|
| `data.input_folder` | Extracted sequence directory on your machine |
| `data.output` / `--output` | Output root; `run.py` appends `scene` |
| `device` | Tracker's logical CUDA device |
| `mapping.backend: flow4d` | Select the shared static–dynamic mapper |
| `mapping.flow4d.device` | Mapper's logical CUDA device |
| `mapping.flow4d.nonrigid_evidence` | Enable measured-depth/flow evidence |
| `mapping.flow4d.temporal_motion_support` | Retain supported evidence through valid correspondences |
| `mapping.flow4d.raft_weights` | Local RAFT checkpoint |
| `mapping.flow4d.refine_iterations` | Automatic final map-refinement budget; zero disables it |

`mapping.final_refine_iters` belongs to the original mapper and does not control Flow4D refinement. The motion-support profile uses GMM temporal opacity/rotation. Alternative Fourier, geometric-window, and mask-source experiments are not automatically selected.

When using `CUDA_VISIBLE_DEVICES`, device indices in YAML are relative to the visible device list. For a single visible GPU, set both devices to `cuda:0`. Choose an idle physical GPU yourself; the direct command does not launch a scheduler or reserve other devices.

## Run a sequence

Create the local override shown in the root README, then:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --config configs/flow_droid/local_sitting_rpy.yaml \
  --seed 43 --output ./Outputs/sitting_rpy_motion
```

For a short pipeline check, use a separate output directory and `--max-frames 40`. This still uses the configured refinement budget and is not a benchmark result. Full experiments omit `--max-frames`.

The sequence name is `freiburg3_sitting_rpy`, so this example writes to `Outputs/sitting_rpy_motion/freiburg3_sitting_rpy/`. Never reuse an archived result directory. Configuration inheritance is resolved relative to the working directory, not the YAML file's directory.

## Processing stages

1. DROID-W-derived tracking estimates poses and uncertainty; geometry-guided initialization and local BA use the configured evidence checks.
2. The mapper consumes snapshots, builds static and dynamic Gaussians, and processes supported additional observations.
3. The online map is saved as `flow4d/before_refine.pt`.
4. Automatic final refinement continues the map optimization with camera poses fixed.
5. The final map and refinement manifest are saved; source trajectory filling and reporting complete before the program exits.

Mapping does not update tracker poses. Extra observations need bracketing keyframes, so incremental processing includes delay; final refinement is an additional end-of-sequence stage. Do not start a second refinement job while `run.py` is performing this stage.

## Outputs to retain

| Relative to the scene directory | Purpose |
|---|---|
| `cfg.yaml` | Effective configuration, including your local data path |
| `video.npz` | Saved source observations/state for supported replay tools |
| `traj/est_poses_full.txt` | Source trajectory used by full-sequence evaluation |
| `flow4d/before_refine.pt` | Map before automatic final refinement |
| `flow4d/flow4d_map.pt` | Final map checkpoint |
| `flow4d/final_refine_manifest.json` | Final-refinement completion record |
| `flow4d/mapping.jsonl` | Mapping diagnostics |

A checkpoint is a saved reconstruction, not a full SLAM-process resume image. Keep the original dataset accessible through `cfg.yaml`; map files alone are insufficient to evaluate the input sequence. Sanitize local paths before sharing configuration files publicly.

## Full-sequence evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_full_sequence.py \
  --checkpoint Outputs/sitting_rpy_motion/freiburg3_sitting_rpy/flow4d/flow4d_map.pt \
  --source-run Outputs/sitting_rpy_motion/freiburg3_sitting_rpy \
  --output Outputs/sitting_rpy_motion/freiburg3_sitting_rpy/evaluation_full \
  --device cuda:0 --pose-source source
```

The evaluator renders every input frame without optimization. Its output directory must be fresh. `--pose-source source` uses the saved source trajectory; `map` uses optimized map cameras for retained nodes. These are different protocols.

Report the image mask, camera source, resolution, and frame selection with each score. The main manuscript uses all-frame reconstruction, including mapping views. A non-training subset or common held-out subset is a different measurement. Inherited scale-aligned trajectory reports are not interchangeable with fixed-scale SE(3) localization results.

## Reproducibility records

- [Motion-support experiment archive](docs/experiments/motion-support-5090-20261104.md)
- [Initialization and BA experiment archive](docs/experiments/localization-four-20261101.md)
- [Automatic final-refinement integration](docs/experiments/automatic-final-refine-20261031.md)
- [Backend implementation notes](docs/flow4d-backend.md)
- [Upstream mapping source and compatibility changes](src/flow_droid/mapping/reference/SOURCE.md)

These records preserve earlier experiments, including unsuccessful candidates. Their machine-specific paths, schedules, and protocol choices are historical evidence, not commands to copy into a new installation.
