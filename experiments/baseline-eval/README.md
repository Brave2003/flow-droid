# Baseline re-evaluation

## Completed local results

`results-5090-complete.json` is the current consolidated inventory: 90
method/sequence records, covering nine BONN and six TUM sequences for MonoGS,
SplaTAM, 4DGS-SLAM, Flow4DGS-SLAM, Flow-Droid and tracker-only DROID-W.
`5090-逐序列结果.csv` contains those records; `5090-数据集均值.csv` contains
the 12 dataset/method means with per-field coverage. Empty values mean missing
or inapplicable, never zero.

`results-fixed-mask-replay-complete.json` and `5090-固定轨迹消融.csv` retain
the 24 fixed-trajectory TUM runs (No mask, YOLO, U-only and U + Motion Support).
Trajectory, video, evaluation frame IDs, replay nodes and seeds are matched;
the U-only replay script differs. These runs have no newly measured tracking
time or ATE. Historical independently tracked U-only results remain separate.

The legacy fixed-input U-only replay classifies nonfinite U as dynamic. It is
retained for provenance, not as a clean U-only ablation; invalid-flow loss
masking is a separate issue. `replay-unknown-u-audit-20261111.json` records
per-observation checks on all six TUM sequences and the snapshot hashes.
`uonly-known-uncertainty-20261111.patch` and
`test_uonly_unknown_20261111.py` preserve the isolated correction and test.
Twenty CPU regression checks and a five-view real-data GPU smoke passed; the
smoke exercised 48,981 unknown U pixels and is not a benchmark result.
All six independently tracked TUM U-only runs have completed, with full-frame
scores, common-reference ATE and stage timings in
`results-online-uonly-tum-20261111.json`. All six corrected fixed-input
U-only replays and full-frame evaluations also completed. Their source records
are in `results-fixed-uonly-valid-20261111.json`; the merged results and
old-invalid-row status are in `results-fixed-mask-corrected-20261111.json`
and `5090-固定轨迹消融-未知值修正.csv`. The real-data smoke receipt is
`fixed-uonly-valid-smoke-20261111.json`.

`results-common-ate-5090.json` uses Flow-Droid's saved per-frame GT and rigid
SE(3) alignment without scale fitting. `common_ate.py` reproduces previous ATE
before computing this common-reference score. For BONN MonoGS only, it removes
the verified constant initial affine camera factor and validates the recovered
relative poses. It does not undo any training bias from that initialization.
Original ATE and source hashes remain in the result file; DROID-W's former
BONN raw-GT reference also differs from the common reference. GT/frame details
are in `results-flowdroid-5090-complete.json`.

Stage times are not additive or an isolated speed ranking. In particular,
4DGS TUM `walking_static` has a paused-supervisor delay in the launcher timer:
retain `train_recorded_s`, exclude it from `train_process_s`, and report its
child `pipeline_excluding_imports` separately. Flow-Droid tracking frame sums
exclude mapping-reply waits but are unsynchronized host timers, not a separate
tracking-stage wall interval. Independent evaluation time stays separate.

`aggregate_runtime_comparison.py` generates
`results-runtime-comparison-20261111.json`: each sequence's mapping and run
time is divided by its input frames, then averaged equally over the nine BONN
and six TUM sequences. Final refinement is the mean seconds per sequence.
For 4DGS the run column consistently uses all 15 post-import child intervals;
the other methods use their recorded process intervals. Timing boundaries,
included internal evaluation and GPU sharing differ, so these are recorded
times, not a controlled throughput benchmark. SplaTAM has no separate
refinement phase in the records.

Baseline PSNR columns preserve both native and post-resized 512x384 grids;
Flow-Droid renders directly on its own grid. Baseline SSIM/LPIPS remain empty
in the consolidated inventory; the later full-image rescore is recorded in
`results-baseline-ssim-lpips-20261111.json`. CUDA IPC warnings are retained
rather than treated as proof of an unaffected result.

The human-readable entry is `../实验结果总账.md`, section 11. Source maps,
raw exports and complete logs remain on the 5090. This collection does not
modify the manuscript or rerun SLAM.

`metrics.py` and `evaluate.py` evaluate an already-exported sequence without
training, fitting poses, or changing the reconstruction. Copies used on the
5090 reside in `~/code/baselines-reval/evaluator/`.

Each input export has a `manifest.json` with an ordered entry for every input
frame, file paths relative to the export for float RGB render, float RGB ground
truth and measured depth in meters, and per-frame RGB/ground-truth timestamps.
`poses.npz` contains paired `estimated_c2w` and `ground_truth_c2w` matrices.
Both inputs must use the same pixel grid and compatible pose associations; a
nonzero distortion coefficient is rejected unless the exporter explicitly
records verified depth-to-RGB alignment. The evaluator does not validate that
an export covers another method's frame set; compare timestamp manifests before
claiming a matched comparison.

- Valid PSNR uses finite positive measured depth intersected with positive
  reference RGB, per channel, and normalizes MSE over selected channels.
- Full PSNR normalizes MSE over all RGB channels and pixels. Both are means of
  per-frame decibel values; they are not PSNR from globally pooled MSE.
- ATE is translation RMSE after rigid SE(3) alignment, no scale fitting, in
  meters, using the paired native exported poses. Pose source, timestamps,
  association threshold and unique ground-truth timestamp count are recorded.
  This is neither interpolated ground truth nor a guarantee of identical support
  across methods.
- The evaluator rejects incomplete exports and refuses to overwrite its output.
  Wall-clock runtime is recorded separately by each method's run launcher and
  is not inferred from this post-processing step.

Run on the 5090 after its exporter has completed:

```bash
cd ~/code/baselines-reval/evaluator
/path/to/method/env/bin/python evaluate.py --export /path/to/reval --output /path/to/new-metrics.json
```

`common_grid.py` evaluates native 640×480 renderings on the Flow-Droid
512×384 grid. TUM uses resize to 528×400 followed by an eight-pixel crop per
edge; BONN uses resize to 512×384 without a crop. Ground-truth RGB is resized
as uint8 with OpenCV linear interpolation, float rendering is resized
linearly, and registered depth uses nearest-neighbor. This resamples the
existing render; it is not a new 512×384 render. BONN exports are accepted
only after RGB and registered depth have already been rectified and the
manifest records verified alignment. Unverified distorted exports are rejected.
Target RGB and depth were compared with the Flow-Droid reader on TUM
walking_xyz frames 0, 428, and 857. BONN candidate loaders were checked for
RGB, depth and pose against the actual reader across nine sequences; an
all-frame pixel check does not independently establish physical sensor
registration. Corresponding input timestamps must also be verified.

```bash
/path/to/method/env/bin/python common_grid.py --export /path/to/reval --output /path/to/new-common-grid-metrics.json
# For verified BONN exports, append --dataset bonn.
```

The active 5090 BONN dispatcher is
`~/code/baselines-reval/bonn-parallel-20261109/scheduler-gpu0-20261110/`.
It adopted existing 4DGS jobs from `scheduler-no-gpu0/` without restarting
them, and can schedule a new 4DGS job on an idle GPU 0. The old dispatcher's
pre-handoff state is preserved in `state-before-gpu0-handoff-20261110.json`;
its current state records the handover.

The Flow4DGS BONN queue is
`~/code/baselines-reval/bonn-parallel-20261109/flow4dgs-resume-after-handoff-20261110/`.
The previous Flow4DGS supervisor exited when its referenced dispatcher was
retired. Its running `box2` and `box3` processes continued; the new supervisor
verified their PIDs, arguments, job metadata, input partition and prior
completed results before adopting them. The old supervisor log retains the
error. The recovery follows explicit dispatcher handover records rather than
treating an old `running` state as current.

GPU launches require sufficient free memory and reject foreign processes;
a process can still start after the check. GPU 3 remains reserved for TUM.

`balloon2` originally exited successfully but its runner rejected a CUDA IPC
warning. The original failed status and warning remain intact. Its acceptance
receipt records the independently validated export and metrics. The isolated
Flow4DGS runner records CUDA IPC warnings but still rejects nonzero exits,
tracebacks, leaked resources and failed subprocesses. Actual failures are
retried at most twice in new output directories; existing output is not replaced.

The TUM continuation is
`~/code/baselines-reval/flow4dgs/recovery-raft-20261109/tum-queue-resume-20261110/`.
It verifies source seals, frame associations and saved metrics before importing
completed jobs, waits for GPU 3 to be free, and retries failures in separate
directories. Flow4DGS precedes 4DGS-SLAM in that queue. Timing logs, raw exports
and native as well as common-grid metrics remain in each individual job.

The Flow4DGS candidate reuses one evaluation-mode RAFT per process and device,
rather than constructing one model per camera. The isolated patch and source
hashes are recorded with the run; both TUM and BONN GPU smokes passed. The
isolated BONN MonoGS candidate records native keyframe ATE as unavailable when
`evo` reports degenerate covariance rather than aborting reconstruction; the
independent all-frame evaluator keeps its own alignment checks.

The 4DGS BONN smoke on GPU 2 completed training and export, then its original
runner rejected a CUDA IPC warning. Per the user's instruction, its existing
11-frame export was independently checked for timestamp associations, stage
records, native metrics and common-grid metrics; the acceptance receipt retains
the warning. Later 4DGS jobs use an isolated runner that records CUDA IPC warnings
but continues to reject tracebacks, nonzero exits and other process failures.

Per the user's instruction, `~/code/baselines-reval/monogs-ipc-continue-20261109/`
records CUDA IPC warnings without stopping otherwise successful runs. The
previously produced 11-frame smoke export passed independent association,
native-metric and common-grid checks under this policy. `queue.py` adopts the
already running first benchmark, preserves per-attempt logs and retries a
failed sequence at most twice; after an out-of-memory failure it waits for an
exclusive GPU before retrying. Results retain warning metadata; accepting a
warning does not prove that its underlying cause has no effect.

For completed TUM exports, `postprocess_monogs_grid.py` and
`postprocess_splatam_grid.py` run the audited common-grid evaluator on the CPU.
They do not retrain or re-render, check the original manifest hash and frame
count, and write separate outputs and provenance under each method's
`postprocess-grid-20261110/` directory.

The short TUM smokes used reduced optimization and are not benchmark results.
The three regression checks in `test_metrics.py` exercise mask normalization,
empty valid support and scale-preserving rigid pose alignment.

## DROID-W tracker

`run_droidw.py` runs the official DROID-W tracker from commit
`c3414af6047d06bafc1a6645d09f23247f3b2cdc` in an independent 5090
environment under `~/code/baselines-reval/droid-w/`. The native extensions
were rebuilt for CUDA 12.8 and SM 120; `compatibility.patch`, the build
manifest, package freeze and per-attempt logs record the adaptation. The
original repository and other environments are not modified.

`input-audit.json` checks all 15 sequences against the existing RGB/depth/pose
associations and ground-truth trajectories. Runs use all associated frames.
The shared evaluator reports metric-scale, SE(3)-aligned ATE against the same
reference as the other local methods. The separately retained upstream ATE
uses Sim(3) and first-frame-normalized ground truth; the values are not
interchangeable. Full trajectories include final BA and non-keyframe filling.

The official tracker configuration has Gaussian mapping disabled. Per the
user's instruction, the benchmark records ATE and the previously requested
timing data only. Upstream timer sections can overlap and are not
CUDA-synchronized; concurrent-run timings are not isolated throughput.

The supervisor's `queue-state.json` lists pending, active, completed and
failed attempts. Each attempt has a distinct directory under `jobs/`; its
`status.json`, `train.log`, effective configuration, official outputs and
`metrics.json` are retained. BONN can share with at most one known BONN job
when sufficient memory is free; TUM runs alone. Existing jobs are not stopped.
`collect_droidw.py` continuously writes `results-summary.json` and
`results-summary.csv` from validated completed jobs. Dataset means remain
empty until every selected sequence for that dataset has completed.

The 160-frame `balloon` smoke passed trajectory coverage, both ATE protocols
and stage-timing checks; it is not a full-sequence result. Two earlier
40-frame attempts are retained: the inherited `evo` was too old, then the
short clip did not contain enough keyframes to initialize the tracker. The
independent environment uses `evo==1.30.6`. The successful smoke logged a
Python resource-tracker warning about one semaphore at shutdown; the warning
and both failed attempts remain in the original logs.

The optional mapping queue was stopped after the user narrowed DROID-W to
ATE-only. Its existing artifacts are retained separately and are not part of
the tracker benchmark; `mapping-stopped-ate-only.json` records the stop.
`model-cache-snapshot.json` records hashes of the reused model weights and
torch.hub source trees at capture time.

The tracker supervisor's idle-GPU handoff is recorded in
`tum-idle-gpu-handoff.json`. It preserves earlier jobs and permits a TUM
sequence only on an unoccupied GPU after checking the other dispatchers.

## Online mask comparison and image-metric rescoring

`online_mask_tum_02.py` runs the No mask and YOLO configurations with
independent tracking on the six TUM sequences. The original workers run on
physical GPUs 0 and 2; `online_mask_gpu1_handoff.py` advances the unstarted
`sitting_xyz` pair on GPU 1. Each GPU runs at most one TUM experiment. Existing
U-only and Motion Support results are not rerun. The source/configuration
manifest, per-attempt logs, intermediate timings, complete-frame metrics, ATE
and final camera-mask checks are retained under
`~/code/Flow-Droid-live-runs/brave/online-mask-independent-20261111/`.
`prepare_online_yolo_masks.py` validates reusable cached detections and fills
the remaining frames before each YOLO run. Its inference time is recorded
separately from tracking and mapping.
`collect_online_mask_tum.py` reads progress without allocating a GPU, verifies
completed metric and trajectory hashes, and writes `independent-summary.json`.
A dataset mean is emitted only after all six sequences for that arm succeed.
All 12 independent runs are complete. `results-online-mask-independent-tum-20261111.json`
is the full local summary; `online-mask-independent-audit-20261111.json` retains
the 12 full result records and checks on frame coverage, metrics, trajectories,
configuration and reference hashes, mask declarations, exit codes and ATE.
The earlier `online-mask-independent-partial-20261111.json` is a historical
1/12 snapshot, not the final result.


`rescore_baseline_image_metrics_executed_20261111.py` is the exact scorer used
for this 5090 batch. It reads saved baseline exports, checks frame ordering and
PSNR against the recorded reference, and computes full-image SSIM and AlexNet
LPIPS on the common 512x384 scoring grid. The input inventory is
`baseline-ssim-lpips-inputs-20261111.json`. The completed scorer used GPU 1;
it did not train or render new maps. The updated
`rescore_baseline_image_metrics.py` also checks every recorded metric dependency
hash before reusing a cached result; older outputs without those hashes are
rejected.
`collect_baseline_image_metrics.py` verifies the per-frame records and source
hashes and reports equally weighted sequence means only for complete dataset
groups. `watch_baseline_rescore.py` collects after the scorer exits, with an
explicit incomplete result if any sequence is missing. All-frame scores include
mapping views, and identical frame selection and scoring grids do not imply
identical cameras or pixel-alignment pipelines.

## Runtime iteration budgets

`iteration-budget-audit-20261111.json` records the executed-path schedules for
the four methods retained in manuscript Table IV, together with source paths
and scope. Map-update counts are per keyframe or mapping node, not per input
frame or per-sequence totals. MonoGS also maps in the background; 4DGS-SLAM
has distinct pre/post-dynamic-start loops and may initialize the map twice.
Both 4DGS methods refine for 1500 outer iterations, while MonoGS refines for
26000 and Flow-Droid for 4500. The historical runtime aggregation retains
SplaTAM even though the manuscript's runtime table no longer displays it.
