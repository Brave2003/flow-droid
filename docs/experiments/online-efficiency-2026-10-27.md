# Online-stage quality and efficiency pilots — 2026-10-27

## Protocol

The implementation adds independent experimental options; default DROID-W
tracking and reference GMM remain unchanged. No new network/native renderer,
GT runtime pose, loop/global BA or map feedback. Source is the same final-DROID
video/U and measured RGB-D used by the previous quality study:
`Outputs/flow4d_reliable_sensor_causal_final_20261027/bonn_balloon`.

Seed43,140 input frames,18 mapped nodes. Control uses1050 init +17×50 mapping
iterations; final refinement is0 in **all** these pilots. This is chronological
mapping replay at fixed **offline-final** poses, not causal end-to-end SLAM.
Training views are separate from122 non-training input frames evaluated with
fixed offline-filled poses and interpolated offsets/log-exposure. No fitting
during evaluation. These122 frames guide method selection and are validation,
not an untouched final test set or independent 3D surface accuracy.

Before-refine observed RGB uses the optimized exp(a)*RGB+b model. Raw RGB,
full/masked PSNR, SSIM, raw/expected depth, candidate-region metrics and coverage
remain separate in JSON. Candidate static/dynamic masks come from U, not GT.
All actual map-camera matrices/frame IDs agree exactly; SE(3) ATE.020214m,
consecutive-node translation RPE.022386m. No tracker gain is claimed.

All GPUs have external jobs. Phase CUDA-event elapsed/wall times, GPU occupancy
and device assignments are retained; timings are **exploratory shared-machine
observations**, not isolated speedups/FPS or real-time acceptance. The source's
front-to-map backpressure and five-pending-node delay are not eliminated by
these backend trials. Report map age/latency in a future live acceptance.

Birth RNG is local seed43, but CUDA accumulation/topology remains nondeterministic.
Control repeat varies from27.150 to27.241dB on validation, with22,337 vs22,010
Gaussians; small differences must not be called established quality gains.

## Independent arms

Control and pilot results before final candidate reruns:

| Arm | Mapping s (shared GPU) | Validation PSNR dB | Raw depth L1 m | Expected depth L1 m | Gaussians |
|---|---:|---:|---:|---:|---:|
| Control |140.3|27.150|.05365|.06006|22,337|
| Control repeat |137.7|27.241|.05497|.06095|22,010|
| Sparse/dense hybrid |140.6|27.217|.05360|.0603|21,957|
| Pixel-footprint birth scales |137.5|27.188|.0538|.0602|20,699|
| Selective insertion |143.4|27.210|.0546|.0614|19,121|
| Sampled point-to-plane |156.2|27.096|.05425|.06097|20,207|
| Cached local rigidity |148.2|27.157|.0545|.0599|21,901|
| Normalized rotating views |77.7|27.230|.05426|.05901|23,374|
| Soft2s target, minimum dynamic work |66.5|26.791|.0581|.0620|21,485|

Sparse flow reduces flow-render calls5962→1442 (76%), but RGB-D renders remain
10,659 and observed total time does not improve. Projections/validity checks
and uploads cost time too. Do not equate skipped renders with wall acceleration.
Normal/rigidity trials provide no demonstrated quality gain here; do not stack
them into the candidate. Soft time truncation loses quality despite preserving
minimum dynamic work. It is not a hard deadline and is not selected.

Rotating3 window views +1 history view reduces RGB-D calls10,659→5334 and
process Torch peak allocation713→343MiB in this pilot. Loss magnitude is
compensated by view count; the same factor is removed from density gradient
statistics. The earlier `views` prototype omitted that correction, grew37,170
Gaussians and is superseded for selection; its results remain immutable.

## Fourier replacement

`temporal_model: fourier` replaces opacity modulation and time rotation; offsets
remain original. Fixed frame/nframes horizon, explicit birth gates and complete
temporal/Adam topology are preserved. Efficient-SLAM @70940c1 is the read-only
port source; hashes/deviations are in `reference/SOURCE.md`.

| Basis | Initial opacity bias | Validation PSNR dB | Raw depth L1 m | Expected depth L1 m |
|---|---:|---:|---:|---:|
| GMM K=3 control |source|27.150|.05365|.06006|
| Fourier K=2 |8|26.658|.05615|.06201|
| Fourier K=3 |8|26.628|.0570|.0646|
| Fourier K=2 calibrated |.4|26.582|.05365|.06121|
| Fourier K=3 calibrated |.4|26.944|.05490|.06238|

Bias8 is nearly saturated; mean final opacity biases remain around8. Bias.4
tests a less saturated starting gate, without relabelling an existing GMM map.
It helps K=3 in this pilot, but standalone replacement still loses RGB quality.
No default promotion follows. K=2 has20 trainable temporal scalars per dynamic
Gaussian versus source GMM25; K=3 has28 and is not parameter compression.
Gaussian counts also differ, so whole-process peak differences cannot be
attributed solely to basis storage. Offsets still scale with nodes×dynamic rows.

## Memory port and tradeoffs

Existing dynamic-only offsets and CPU image/flow archives are retained rather
than counted as new savings. New memory mode releases one-backward offset
graphs, removes redundant detached clones and unused flow screen-gradient
retention, and releases compatibility-camera GPU RGB. Canonical flow means3D
gradients are preserved (unlike an older detach patch). A real CUDA same-map
regression checks equal updates and lower transient allocation.

`memory_low` disables GPU caches: observed peak713→703MiB, validation27.206dB.
The original `memory` pilot was cache-only, before the graph/clone port: it
reduces flow uploads9.48GB→.74GB but raises process peak to789MiB. Its source
hashes identify that prototype. Caches bound resident bytes, not necessarily
lower them; do not describe cache admission as a VRAM reduction. Final memory
mode can enable/disable image/flow budgets independently. No DROID buffer or
historical offset/Adam offloading is introduced.

## Candidate validation and selection

The corrected `contribution_final` scores only born/touched Gaussians and
reduces the map to18,562 points, but validation falls to26.830dB; raw/expected
depth worsens to.05567/.06294m. Reject this center-error proxy. This does not
evaluate the full FastGS footprint method. Early contribution and three
`candidate*` arms (including their corrected `_final` reruns) retain evidence,
but contribution is removed from the selected profiles.

Selected profiles combine **normalized view rotation and low-memory mode**.
GMM and calibrated Fourier K=3 remain separate. The90-iteration variant spends
saved view work on fitting; all variants still have zero final refinement.

| Profile | Map steps/node | Mapping s (shared GPU) | Validation PSNR dB | Raw/expected depth L1 m | Gaussians | Torch peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Control |50|140.3|27.150|.05365/.06006|22,337|713|
| Control repeat |50|137.7|27.241|.05497/.06095|22,010|707|
| `online_selected` GMM |50|75.5|27.228|.05413/.05824|23,036|327|
| `online_selected_budget` GMM |90|124.5|27.410|.05358/.05920|21,926|321|
| `online_selected_fourier` K=3 |50|78.6|26.939|.05473/.06043|22,468|311|
| `online_selected_fourier_budget` K=3 |90|126.6|27.196|.05367/.06167|21,077|303|

The50-step fast profile reduces training-view quality: full observed PSNR
27.609dB versus control28.124, dynamic-candidate masked PSNR29.400 versus30.344.
Do not claim that validation parity preserves every reconstruction metric.
The90-step GMM profile recovers/improves training full RGB to28.468dB and
dynamic-candidate PSNR to30.928dB (not GT dynamic quality). Validation improves
by.17–.26dB against the two controls, with similar/lower depth errors. This is
a modest single-seed signal, not final multi-sequence acceptance.

GMM90 executes2580 total map iterations versus1900 control, but RGB-D renders
fall10,659→8734. GMM50 selected uses5334. Reduced simultaneous views dominate
the peak-memory reduction; it is not solely a Fourier/parameter compression
claim. GMM90 later-node mean/P95 are6.51/9.73s versus control7.50/11.39s.
Even these lower costs remain far from real-time map updates. At matched90
steps/node, Fourier loses.214dB versus GMM and expected-depth error grows4.2%.
Its smaller observed process peak does not establish a favorable quality/cost
tradeoff. Keep the implemented frequency model optional; retain GMM for the
quality candidate. All28 pilot processes and their validation evaluations
completed with exit0; none of this establishes full-sequence acceptance.

Qualitative validation reveals a remaining failure: the fast balloon at input96
is rendered at a visibly wrong intermediate-frame position. Person boundaries,
hands and legs also have errors. Aggregate PSNR and U-candidate partitions can
hide small fast objects. Eighteen map-time nodes and linear offset interpolation
are plausible limitations, not yet isolated causes; camera error and flow
correspondence remain alternatives. Do not claim dynamic reconstruction solved.
Next targeted work should distinguish motion-time sampling from map capacity
under a fixed budget, with reliable non-keyframe poses and explicit visibility.

## Artifacts and verification

`Outputs/online_efficiency_20261027/` contains each arm's effective config,
video/script/source hashes, CPU RGB-D/flow observations via parent references,
before/final reconstruction archives, named Adam/Fourier state, per-node stage
events/counts/memory, per-iteration selected window/history IDs, paired camera
ATE/RPE, all122 validation records and GPU occupancy/status/console logs.
`summary.json`/`.csv`, `quality_time.png`/`.pdf` and the retained driver/summarizer
are reproducible generated artifacts. They are git-ignored.
`validation_curves.png`/`.pdf` and `validation_metrics.csv` show selected variants
per input. `selected_budget/bonn_balloon/validation_images/` retains all122
observed renders; `qualitative_selected_budget.png`/`.pdf` compares measured RGB,
render and errors at55/96/125. Image export is a separate evaluation with no
optimization and is excluded from mapping benchmark time.

Review findings were reproduced then fixed: historical plane/rigidity birth
eligibility, rejected sparse NaN gradients and dense correction before hybrid
budget exit. Subsequent regressions cover graph-release equivalence/allocation,
Fourier bias initialization and density-statistic scaling. Contribution scoring
also excludes unborn and untouched rows (radius visibility alone is insufficient);
affected contribution/candidate arms are rerun with `_final` names. Earlier
contribution/candidate numbers are prototypes, not final selection evidence.

Limits: single short sequence/seed, CUDA variance, shared GPUs, final-pose replay,
no new final-refinement comparison, no full-sequence live latency/ATE acceptance,
no independent surface evaluation or dynamic start/stop/occlusion GT. Preserve
reference defaults and validate across seeds/sequences before any promotion.
