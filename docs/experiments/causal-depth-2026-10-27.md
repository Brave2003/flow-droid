# Causal localization and depth reliability study

## Implementation and controlled scope

Starting commit `3a643e7`, single existing flow-droid environment. The default
profiles, original DROID 2D uncertainty/affine/CUDA BA, sparse map keyframes and
Flow4D reconstruction losses/budgets remain unchanged. Loop/global BA is off.

The opt-in causal path reuses MotionFilter's features and the existing filler
solver. Two past keyframes initialize constant velocity and provide pose-only
constraints. Sensor mode temporarily uses measured reference depth where valid,
with estimated-depth fallback at holes. Temporary state and source disparities
are restored. No new network, frontend, queue/pipeline or renderer is added.

Real CUDA testing found that FactorGraph.update always upsampled and rewrote
reference depth, even during motion-only optimization. The causal path now
disables that postprocessing; default/keyframe/offline behavior stays unchanged.
A CUDA regression checks **all persistent video tensors exactly**, including
scratch initialization, source depth and affine state. CPU injection tests cover
counter/source restoration on exceptions and full-buffer refusal.

The optional reliable prior rejects 3x3 neighborhoods containing invalid depth
or depth spread above max(3cm,3% of depth). Only frontend prior entries are
removed. Backend sensor observations/RGB supervision remain complete; original
uncertainty still supplies motion candidates and source-view tracking weights.

## Causal protocol and complete logging

Input: Bonn balloon. Poses: C2W meters. Explicit reader frame IDs, SE(3) rigid
alignment, **no scale fitting**. Alignment is post-hoc evaluation and never
enters optimization. Causal estimation sees only the current frame and past
keyframes. Reference IDs are stored and verified to precede each input.

Every input has a journal row. First83 frames are warmup with null poses;
140-frame experiments have 57 causal poses, full439 has 356. Warmup is not
counted as successful tracking or silently filled with GT. No failed pose
records occurred in these completed runs; that is not an accuracy guarantee.

`causal_metadata.json`: config, source hashes/commit, GPU visibility, counts,
status, mean/P95 tracker step and Torch peak allocation. Per-input journal:
pose/status, reference IDs, tracker seconds, mapping wait, retained keyframe
count and last computed prior statistics with their own input ID. Source depth
cached in the inherited mono_priors directory is identified by config source.

Offline filling remains an explicitly separate diagnostic. Its poses and ATE
must never be labeled causal, and metrics on a different frame subset must not
be compared as if matched. Reports also evaluate offline poses on causal IDs.

## Full439 inputs, seed43: causal frames83–438

| Same causal path / prior | ATE RMSE m | Translation RPE RMSE m |
|---|---:|---:|
| Learned depth control | .05674989 | .00819859 |
| Raw measured depth | .04053535 | .01245084 |
| Reliable measured depth | .02884699 | .01010844 |

Relative to raw sensor, reliability reduces ATE28.8% and translation RPE18.8%.
Relative to learned control, ATE improves49.2% but translation RPE worsens23.3%.
This fails joint noninferiority and does **not** justify default adoption.
All three runs log439 inputs /83 warmup /356 tracked /0 failed records and
retain the original sparse keyframe policy.

## First140 inputs: three matched seeds, causal frames83–139

| Prior | Seed | Causal ATE m | Causal translation RPE m |
|---|---:|---:|---:|
| Learned | 43 | .03521642 | .00772245 |
| Learned | 44 | .03471731 | .00924675 |
| Learned | 45 | .03520392 | .00719009 |
| Reliable sensor | 43 | .02108149 | .01117412 |
| Reliable sensor | 44 | .01741577 | .01034616 |
| Reliable sensor | 45 | .01582683 | .00869780 |
| Learned mean | — | .03504588 | .00805310 |
| Reliable sensor mean | — | .01810803 | .01007270 |

The ATE/RPE tradeoff persists; the short sequence has only57 valid causal
poses per run. Full-sequence evidence is one seed/scene, not a broad benchmark.

For continuity, full **offline-filled**439-frame metrics are separately:

| Prior | Offline ATE m | Offline translation RPE m |
|---|---:|---:|
| Learned | .07550973 | .00846164 |
| Raw sensor | .02633658 | .01083751 |
| Reliable sensor | .02660689 | .01057987 |

The filter does not improve every metric: full offline ATE slightly worsens.
Do not substitute these offline numbers for the causal table.

## Diagnostics and discarded variants

- Fixed-final-keyframe interpolation had RPE .003674m versus filled .012518m
  on the earlier sensor140 run, with similar ATE. It uses future frames and
  only diagnoses offline filling jitter; it is not a proposed online result.
- A single past BA reference did not consistently beat two references. No
  reference-count tuning flag was retained; the final path uses two.
- Static U/depth-weighted RANSAC/PnP refinement gave short causal ATE .021651m,
  RPE .012105m versus reliable-sensor .021081m/.011174m. It was removed from
  live code; its source/results remain under the prototype run directory.
- Early causal/latest-reference runs before the upsampling fix are diagnostic,
  not persistent-state acceptance. Accepted runs are the final/full/seed44/45
  paths listed below. No GT was used by any runtime estimator.

## Artifacts and verification

Relative to DROID-W:

- `Outputs/causal_depth_study_20261027/summary.json`: all10 accepted tracking
  runs, coverage, causal/offline metrics, per-run timing/memory.
- Same folder: `causal_errors.png`, `.pdf`, `causal_ate.csv` and
  `evaluation_provenance.json`; figures show the full439 input range with
  warmup shaded, and all three causal error curves.
- `Outputs/flow4d_{learned,sensor,reliable_sensor}_causal_full_20261027/bonn_balloon/`:
  full controls, journal, source/config metadata, evaluator report and console.
- `Outputs/flow4d_{learned,reliable_sensor}_causal_seed{44,45}_20261027/bonn_balloon/`:
  remaining short seeds. Seed43 short controls use `_causal_final_20261027`.
- `Outputs/flow4d_rigid_sensor_causal_20261027/bonn_balloon/prototype_source/`:
  discarded PnP implementation, not a production mode.

All10 journals were checked for contiguous input IDs, complete terminal status
and past-only references. Shared-map GPU smoke: 110 inputs,14 nodes, original
Flow4D renderer, both motion classes and paired exports. Source hashes match
final runtime files and checkpoints are finite. This uses2-iteration smoke
budgets and establishes lifecycle integration, not reconstruction quality.

93 tests pass, including actual CUDA state-invariance and source-depth tests;
activation and diff checks pass. Fresh independent read-only review found no
blocking issues. No high-budget reconstruction, novel-view/surface quality or
matched original Flow4D comparison was performed this round. Concurrent GPU
scheduling and retained offline filling prohibit claims of speed improvement.

## Next decision

Keep both options off by default. Depth reliability helps the RGB-D candidate,
but local geometric/correspondence inconsistency still needs investigation:
more iterations, stronger priors and extra robust PnP did not solve it. Next
is cross-view depth/visibility consistency and observed residual diagnostics,
then matched causal ATE/RPE and reconstruction. Do not add more model capacity
or stack Gaussian-efficiency modules to conceal this localization tradeoff.
