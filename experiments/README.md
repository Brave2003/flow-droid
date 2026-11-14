# Experiment archive

This branch retains experiment-running and evaluation source beside the final application. `baseline-eval/` contains the local evaluation drivers, tests, records and tables; duplicate online driver and YOLO preparation scripts remain in `studies/online-mask-20261111/driver.py` and `scripts/prepare_online_yolo_masks.py`. `remote-snapshot/` mirrors selected paths below `/home/brave/code` on `flow-brave-jump`. Files are byte copies, not portable rewrites. `source-provenance.json` lists the original host, absolute path and SHA-256 of each copied file.

## Revision and execution provenance

The system results use the sealed base `b5bc2b07ad53e655662cb9fdb9012c6a942f4e10`, not the later mask-source application revision `657ca85b98a953a96f280888b5f30b1120a78532` or integrated main. The online source is that sealed base plus its eight archived changed/added files; its `source_manifest.json` records the full source hashes and seal. Fixed-replay U-support/YOLO/none used the mask-source snapshot; corrected U-only used `u-only-valid-20261111`, whose `SOURCE_REVISION` identifies base `ebdc21194629cfb1685e13ebdd79abd67111b366` plus the uncommitted mask-source snapshot. Its archived Python overlay includes the corrected core, mask selector, replay CLI, evaluator, smoke and regression test. The pre-correction U-only results are historical, not the corrected result.

The copied `motion-20261103/runner.py` and `compat/sitecustomize.py` are captures of the current files on the execution host. No execution-time runner hash was recorded, so the runner is not asserted to be the exact executed version. The DROID-W environment freeze files are existing historical records; no pinned Flow-Droid interpreter freeze was found. Results, configs and manifest files are records, not bundled datasets or replay archives.

## CPU-side use

From the repository root, reproduce the recorded runtime aggregation (choose an output path that does not already exist):

```sh
python experiments/baseline-eval/aggregate_runtime_comparison.py /tmp/flow-droid-runtime-check.json
```

Install `pytest` in your development environment for the mask-study checks; the baseline checks use `unittest`. Both require the project's Python dependencies:

```sh
CUDA_VISIBLE_DEVICES= python -m pytest tests/test_mask_source.py tests/test_online_mask_revision.py tests/test_prepare_mask_source_inputs.py tests/test_mask_source_study_queue.py -q
(cd experiments/baseline-eval && PYTHONPATH="../..${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES= python -m unittest test_metrics test_common_ate test_common_grid test_collect_droidw test_collect_mapping_droidw test_image_metric_resume -v)
```

The image rescorer also imports `src.flow_droid.mapping.reference.loss_utils`; make the repository root importable when invoking it. GPU runs require the original inputs and environment described below. The real corrected replay driver's entry points are `python experiments/baseline-eval/fixed_uonly_valid_20261111.py prepare` and `... start`; these are historical machine-specific campaign operations, not a dry run, and require its expected run tree, source snapshot, prepared videos and GPU resources. Its `prepare` refuses to overwrite the campaign directory. The independent online driver and its actual procedure are documented in `studies/online-mask-20261111/README.md`.

## Reconstructing source without changing main

Use a separate disposable directory and the reachable Git objects, not the main working tree. For the online source, export `b5bc2b07ad53e655662cb9fdb9012c6a942f4e10` with `git archive`, then overlay the eight files in `remote-snapshot/Flow-Droid-live-runs/brave/online-mask-independent-20261111/source/` preserving relative paths. Compare against the archived `source_manifest.json`. For corrected U-only, export `ebdc21194629cfb1685e13ebdd79abd67111b366` and overlay `src/`, `scripts/`, and `tests/` from `remote-snapshot/Flow-Droid-run-snapshots/brave/u-only-valid-20261111/`, plus its `smoke_replay.py`. The archived overlay contains the Python files differing from that base, plus unchanged supporting files; native submodule contents must be restored separately at the base revision's recorded pins. The old baseline patch is retained as evidence, not applied on top of the already corrected overlay.

The corrected U-only snapshot is replay-only and has no `run.py`. Remove the inherited tracker entry point from the disposable reconstruction, as shown below.

Example, from the repository root, with an empty disposable destination:

```sh
mkdir -p /tmp/flow-droid-uonly-source
git archive ebdc21194629cfb1685e13ebdd79abd67111b366 | tar -x -C /tmp/flow-droid-uonly-source
cp -a experiments/remote-snapshot/Flow-Droid-run-snapshots/brave/u-only-valid-20261111/. /tmp/flow-droid-uonly-source/
rm /tmp/flow-droid-uonly-source/run.py
```

Reconstruction preserves source semantics; it does not recreate the original execution environment or change the absolute paths in scripts/configs. Verify hashes against the original campaign's records before claiming an exact historical rerun.

## Historical machine paths and external prerequisites

`/home/brave/code/Flow-Droid-live-runs/brave/` holds campaigns, outputs, input trajectories, videos and masks; selected configs and manifests are archived under the corresponding `remote-snapshot` path. The 15 final system `cfg.yaml` files were selected from the `sources.run` paths in `results-flowdroid-5090-complete.json`. Replay preparation records include scientific, rpy recovery and restart variants; the driver selects them by scene. `/home/brave/code/Flow-Droid-run-snapshots/brave/` holds execution source snapshots. `/home/brave/code/baselines-reval/` holds baseline checkouts and the shared evaluator; selected evaluator, orchestration and DROID-W environment records are archived, not the baseline code trees. The DROID-W baseline upstream revision was `c3414af6047d06bafc1a6645d09f23247f3b2cdc`.

The original jobs additionally require the MonoGS, SplaTAM, 4DGS, Flow4DGS and DROID-W checkouts and their environments; BONN/TUM datasets (`/home/brave/code/Flow-Droid-data/` on the run host, versus `/mnt/data/dataset_archive/zhaoyong/` in canonical configs); the Flow-Droid Python 3.10 environment at `~/.local/share/flow-droid/env/bin/python`; RAFT and YOLO model weights; LPIPS/AlexNet weights; per-scene `video.npz`, trajectories, maps and YOLO mask caches. The YOLO asset environment was `/home/brave/code/flow-droid-tools/mask-source-study-assets/`. These data, models, caches and binary run outputs are intentionally not archived. Some launchers also encode machine-specific GPU indices/UUIDs. Restore or deliberately map those paths outside the archive before running; no path remapping is performed here.

## Consolidation verification

Checked on 14 November 2026 in an isolated checkout using the existing execution environment: all four application/study CLI help commands, native extension imports, the motion-support configuration with local RAFT weights, 20 mask-study regression cases, 14 baseline-evaluation regression cases, and runtime aggregation over five methods and 15 sequences succeeded. No complete GPU experiment was rerun.

Source-copy hashes were checked for all 175 archived files. Source reconstruction matched all 397 online manifest entries and all 208 Python files in the corrected U-only snapshot.

The full CPU test run reported **496 passed, 40 skipped, 4 failed**. Two failures require canonical BONN dataset paths absent on this host; one requires an old absolute-path native-gate receipt; one historical stage-validation test supplies a shallower attempt path than the runner expects. Application code and existing tests were not changed to conceal these failures.
