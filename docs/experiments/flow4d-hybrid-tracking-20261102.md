# Flow4D hybrid tracking matrix — 2026-11-02

This records the new validation harness and its protocol. The twelve full runs,
twenty-four full renders, independent numerical audit, and quality conclusions
are **pending**. No full-sequence quality values are reported here.

Harness verification:28 focused CPU tests passed. The complete CPU suite with
CUDA hidden discovered463 tests:424 passed and39 existing environment-dependent
tests skipped; no failures/errors. Logs and RED/GREEN evidence are recorded in
the Task3 implementation report. The safe default dry-run and a synthetic
matplotlib export/hash fixture also passed; the latter is not quality evidence.

The accepted bootstrap+BA policy is present in every arm. The only arm switches
are per-input flow initialization and the per-input past-map camera solve:

| Arm | Flow initialization | Causal map-camera iterations |
| --- | --- | ---: |
| accepted | off | 0 |
| flow_init | on | 0 |
| map_refine | off | 15 |
| combined | on | 15 |

Each arm runs full Sync332, Sync2358 and Box2677, stride1, seed43, GMM,
init1050/per-node50/automatic final4500 with final isotropic weight0. The accepted
calibration, hybrid depth, uncertainty/affine/DINO, local BA and keyframe policy
are preserved. Loop closure, online global BA and final global BA remain off.
The controller compares every effective option with the accepted scene profile,
allowing only the two switches, inheritance bookkeeping and output destination.

## Native readiness evidence (preflight only)

The parent supplied `preflight/native_gates_receipt.json` under the artifact root
below. Its SHA256 is
`07ecd9c58fc68793e2863be183f4161e1dd58a375d6b8db17b5403b8eeee8dca`.
The harness validated this receipt against the frozen source seal at
`3049571919e6e0d14a431e2d2daf8ed3109b33d5`, its three real successful closed
workers, all160 source/refined rows, all20 final-refinement iteration records,
source hashes, actual activation, gradients, and pinned invariance receipt.
These are readiness gates, not full quality results. Failed/earlier attempts
remain in preflight and are excluded from the formal twelve.

No GPU job was launched during harness implementation. The native gates and
invariance experiment were executed and verified by the parent. Final integrated
source review and the formal clean source seal remain parent execution steps.

## Execution and restart

Run from the worktree root with the dedicated environment:

```bash
PY=/home/zhaoyong/miniconda3/envs/flow-droid/bin/python
M=/mnt/data/dataset_archive/zhaoyong/flow_droid_artifacts/DROID-W-Outputs/localization_hybrid_tracking_20261102

# Safe default: validate configs and print the36stage graph summary; no GPU query.
CUDA_VISIBLE_DEVICES='' "$PY" scripts/run_flow4d_hybrid_matrix.py --root "$M"

# Parent runs this from a persistent tool session after independent review.
"$PY" scripts/run_flow4d_hybrid_matrix.py --run --expected-head "$(git rev-parse HEAD)" --root "$M"

# Resume uses the same command and unchanged source; interrupted attempts require
# explicit retry selection and receive new attempt directories.
"$PY" scripts/run_flow4d_hybrid_matrix.py --run --expected-head "$(git rev-parse HEAD)" --root "$M" --retry-failed

# Reproduce collection only after all36 real stages are complete and closed.
CUDA_VISIBLE_DEVICES='' "$PY" scripts/run_flow4d_hybrid_matrix.py --collect --root "$M"
```

Do not edit the sealed runtime while any formal job lives. Do not start admission
inside a finite systemd service. One output flock excludes concurrent controllers.
The inherited worker starts a dedicated session, records the actual command and
child return code, waits for descendants and cleans only revalidated owned
processes. A child exit0 plus a late descendant traceback is failed evidence;
missing return-code receipts remain interrupted. Fresh attempts preserve failures.

The scheduler permits one training task plus one evaluation task per physical
GPU1/2/3, at most two tasks. It charges running/orphaned centrally owned preflight
and formal groups. It queries actual free memory before launch and waits60seconds
after a launch before considering another task on that GPU. Free-memory reserves
default to18000MiB train and6000MiB evaluation, and cannot undercut any observed
native/formal sampled peak plus1024MiB. These are conservative admission reserves,
not exact memory maxima or claims that concurrent tasks are isolated benchmarks.

## Seals and completeness

`source_seal.json` pins the clean formal HEAD, tracked runtime sources/scripts/
configs, inherited worker dependency, native libraries, DROID/RAFT weights,
LPIPS package version/source/linear weight, cached AlexNet weight and relevant
package versions. Every gated runtime file and native/weight pin must match the
passed native snapshot; only the two new harness scripts may be added. This is
an explicit runtime/evaluation dependency seal, not a complete environment lock.

`input_seal.json` uses the new accepted configs and actual rectified-depth CPU
reader associations. It pins RGB/depth/GT lists plus every associated raw RGB and
depth file by resolved path, size, mtime and SHA256, retaining association order.
GT is used only for evaluation. Initial/resume and final collection hash all input
files; each admission rechecks input stats. Source/native/weight seals are checked
before launches and before/after collection.

Training completion requires a real successful closed worker, full source and
source-journal coverage, exact effective config, source-commit/hash provenance,
final4500 manifest, every actual refinement iteration1..4500, a complete map
checkpoint and valid actual training-node IDs, work journals and no child error.
Enabled refinement additionally requires one validated selected row per input
and complete independent online metadata. Source status/pose, fallback identity,
strict past information horizon and availability are checked. Full runs with
all rejected flow fits or all map fallbacks remain valid negative experiments;
positive activation is required only by native readiness gates.

## Cameras and fair support

Each run renders its own map twice, across all reader inputs:

- `own_source`: that run's full offline-filled source cameras.
- `selected_online_mixed`: on tracked inputs, controls use their own immutable
  causal source and map arms use their selected refined result, including explicit
  original-source fallback. Only untracked warmup/failed inputs use that same
  run's offline-filled table. The full mixed render is not an online trajectory.

No run uses another run's cameras. Each mixed adapter retains its own config,
complete trajectory, per-frame origins, input/output hashes and explicit lists of
tracked, refined, fallback and non-online filled IDs. Validation reconstructs the
adapter from immutable journals; declared hashes alone are insufficient. Missing
refined rows never become offline-filled tracked cameras.

Trajectory reporting separates immutable causal source, fallback-inclusive
selected online output, full offline-filled source, and actual mapper source/
active nodes. Main online comparisons use the tracked-ID intersection of all four
arms. All scopes use uniformly normalized reader-native GT, scale1 SE3 ATE and
nearest actual1second pairs within±0.03seconds. Pair IDs remain explicit. Sim3 is
diagnostic only; insufficient pose support is reported unavailable.

One common nontraining set per scene is the complement of the union of all four
actual checkpoint training-node lists. Both full-render families aggregate exactly
this same set. An additional online NT diagnostic intersects it with common
tracked support. Missing/nonfinite LPIPS, SSIM, PSNR or depth entries invalidate
formal render coverage. Per-frame training masks, reported means, camera hashes,
raw/observed and full/valid masks are checked against the actual run.

## Generated evidence

All generated evidence stays outside the source worktree at `$M`:

- `jobs/<scene>/<arm>/<stage>/attempt-NNN/`: real job/launch/worker state, rc/log,
  sampled owned NVML, training outputs or full render output and mixed adapter.
- `evaluation/<scene>/<arm>/`: checked links to completed attempts and trajectory
  reports. `training_evidence.json` retains checkpoint/config/journal/work pins,
  actual nodes, Gaussian totals/static/dynamic counts, online mapping work,
  activation/fallback/support/update/gradient distributions and worker wall/peak.
- `matrix_summary.json`, `matrix_results_table.md`, `reconstruction_metrics.csv`,
  `trajectory_metrics.csv`: current actual results once all stages complete.
- `matrix_results.png`, `matrix_results.pdf`, `plot_data.json`: matplotlib plots
  driven by ordered actual result data, with source CSV/summary and image hashes.
- `completion_receipt.json`: emitted only after all36 real successful exits,
  strict artifact validation, no centrally owned groups and final seal rechecks.

Source tracking, initializer, queue wait, handler and solver timing distributions
stay separate. Work counts are journal-reported; sampled PGID-owned NVML and
concurrent worker wall are not exact allocation peaks or isolated throughput.
The three single-seed scenes do not establish statistical significance or a
universal improvement. Independent reproduction and final quality interpretation
are still pending the parent-owned formal execution.
