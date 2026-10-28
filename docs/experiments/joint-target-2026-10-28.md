# Joint localization and reconstruction target — 2026-10-28

## Protocol and current decision

Target: original DROID-W localization and better reconstruction than actual
original Flow4D. This is a140-input Bonn balloon prefix, seed43, not full-sequence
or multi-seed acceptance. Original DROID learned prior, DINO/U/affine/local BA
remain unchanged; loop/global BA and map feedback remain disabled. Implementation
`c793c03`; training runs began at `b9d5461` with captured dirty-source hashes.
No new default is promoted from a single pilot.

The useful change is separating motion observation times from camera
keyframes: dense nodes capture the balloon's direction change that sparse
linear offsets miss. Fourier opacity/rotation capacity does not itself add
missing position observations; increasing those coefficients is a separate
mechanism. Initial static/dynamic render inspection confirms the balloon
already belongs mainly to the dynamic map, rather than purely static leakage.

Artifacts: `Outputs/joint_target_20261028/`, and the adjacent
`joint_target_{droid_control,quality,rectified,structural}_20261028/bonn_balloon`.
Native source is read-only `Flow4DGS-SLAM@ecb4e94`. Its original frontend/YOLO,
RGB-D map and1500-step refinement run unchanged with CLI-default50 mapping steps,
initialization1050, GUI/W&B disabled. Only evaluation is replaced by explicit
map/camera exports; original scalar rendering metrics are null. Source native
tracking/BA remain active. The original GT world gauge is used only atframe0,
verified by the initialization journal. No later GT reset occurred.

Before/after archives preserve white native background; adapter maps use black.
An absent background field in old archives retains black. Native camera cleanup
requires reloading measured RGB-D for export, preserving actual R/T. Historical
frontend exposures may be absent; native source rendering evaluates raw RGB.
Source stage snapshots, source hashes, actual140 camera poses and input paths
are retained. Original and DROID RGB/depth filename associations match exactly.

Common evaluation uses the same59 inputs excluded from the **union** of native
28 and dense64 training nodes. All maps render at384x512 with common DROID
calibration, valid positive-RGB/depth support, rectified reference depth and
their own estimated camera trajectories. No pose, exposure or geometry is fitted
at evaluation. Joint/dense observed RGB follows its trained stage model; raw
canonical RGB remains separately reported. Linear offsets/log-exposure and
endpoint hold apply between map times. These are unseen mapping inputs,
not arbitrary novel views or independent surface accuracy. Native comparison
using unrectified reference depth changes its before raw/expected L1 from
.04636/.05242 to .04586/.05167m; RGB is essentially unchanged.

## Localization control

SE(3), no scale fitting, original associated GT;140 offline-filled estimates:

| Actual run | ATE m | Translation RPE m | Keyframe ATE m |
|---|---:|---:|---:|
| Clean DROID tracker only |.04051997|.01008731|.04206530|
| Original frontend + selected mapper |.04052152|.01008825|.04206631|
| Mapper-only depth rectification |.04052071|.01008676|.04206582|
| Auxiliary online DSSIM |.04052005|.01008860|.04206575|

All have18 final keyframes and140 filled poses. This supports unchanged
frontend behavior in this prefix, not causal per-frame or long-run acceptance.
On the same DROID-registered Bonn GT, actual original Flow4D SE(3) ATE is
.01207879m, translation RPE .00698574m (`native_registered_trajectory.json`).
Its native GT convention gives .01807054/.01397852m instead: DROID's dataset
reader applies an additional Bonn GT transform. Identical RGB/depth association
does not imply identical GT camera conventions. Preserve both reports; use
the common registered GT for cross-system comparisons. Original Flow4D is
a separate tracker, not the user-requested DROID localization control.

## Reconstruction on the common59 inputs

PSNR columns are valid-RGB-D masked / full observed RGB. Both depth measures
are conditional on valid measured depth; lower is better.

| Method/stage | PSNR dB | Full PSNR dB | SSIM | Raw depth m | Expected depth m |
|---|---:|---:|---:|---:|---:|
| Joint18×90, before |26.553|24.953|.8610|.06174|.06483|
| Joint rectified, before |26.436|24.847|.8587|.06271|.06565|
| Joint online DSSIM.2, before |26.857|25.152|.8780|.06830|.07105|
| Fixed-final-pose18×90 rectified, before |26.401|24.868|.8579|.06111|.06523|
| Fixed-final-pose64×25 rectified, before |27.530|25.550|.8626|.05460|.05557|
| Fixed-final-pose64×50 rectified, before |28.304|26.085|.8756|.04798|.05110|
| Original Flow4D, before |27.983|25.791|.9003|.04636|.05242|
| Dense50 +1500 refinement,3 views/step |28.598|26.247|.8864|.05271|.05915|
| Original Flow4D +1500 refinement,10 views/step |29.153|26.643|.9133|.04327|.08806|

Before refinement, dense50 observed PSNR exceeds native by.321dB, but raw
canonical PSNR27.631 remains below native27.983 and SSIM is lower. After the
3-view refinement it still trails native by.556dB; expected depth is better
but raw depth is worse. Do not report universal reconstruction superiority.
The different observation schedules, masks, poses and render budgets are part
of end-to-end system comparisons, not isolated mechanism attribution.

Frame96 is unseen by all compared maps. Before refinement observed masked
PSNR: joint24.165, native26.791, dense25 28.398dB. Balloon position improves
with denser map times; single-frame gains do not establish overall superiority.
Images: `frame96_comparison.png`, `common_curves.png`; per-frame renders and
raw metrics remain in each validation directory.

## Controlled diagnosis and cost

Full140 final DROID estimated poses/U are reused offline. Additional map
observations are1 mod3 inputs plus original keyframes; original U is retained
at keyframes and RGB current-to-past RAFT warps the preceding keyframe U
elsewhere. This is an approximation using final U, not causal uncertainty or
new learned semantics. No GT pose enters fitting. Standalone preparation
takes10.07s and46 extra RAFT calls; CUDA/RAFT numerics are not bitwise stable.
The retained helper reproduces IDs/poses exactly and U within2.98e-6, with
one .7-threshold pixel difference from the diagnostic archive.

On the same76 inputs absent from18/64 training-node union, fixed-pose18×90
vs64×25 gives26.4247→27.5352dB, raw depth .061207→.054776m and expected
depth .065281→.055721m. Both initialize1050 steps; total Gaussian updates
2580 vs2625. Actual map/render/network work differs. Map journal time is
94.63→112.83s; complete replay including evaluations96.38→133.77s, plus
observation preparation. Mapper peak322→381MiB, Gaussians19,358→25,300.
This is a quality improvement at higher wall/memory cost, **not a speedup**.

Dense50 map time265.24s,27,280 Gaussians,391MiB peak;3-view refinement144.15s,
411MiB total peak,9000 recorded RGB-D renders and8906 flow renders. Complete
offline replay including evaluation433.01s, plus preparation and separate
tracking. Native before-refinement end-to-end415.74s, source map journal
260.32s including54 calls/1377 map iterations (initialization counted
separately); complete native run943.82s. Native refinement samples10 views,
the selected low-memory adapter3. Timing is exploratory on shared hardware,
different resolutions/protocol workloads; no matched end-to-end speedup,
hard deadline or real-time claim. Mapper peaks exclude DROID GPU memory.

Rejected trials: two frozen-map flow-offset bootstraps reduce masked PSNR
27.3383→27.0232/26.9754 on their own fixed subset. They are not ported.
Mapper-only rectification loses about.14dB; online DSSIM improves RGB/SSIM but
worsens geometry and raises joint map peak323→508MiB. Keep these optional.
Fourier and prior memory optimizations remain available; this experiment
retains GMM to isolate observation scheduling.

## Reproduction and verification

See `docs/flow4d-backend.md` for preparation/replay and common-frame evaluation.
The actual native baseline can be reproduced without editing reference source:

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1 python scripts/run_flow4d_reference.py \
  --output Outputs/new_native_reference --frames 140 \
  --weights-dir /path/to/existing/Flow4D/pretrained
```

The weights directory needs existing `raft-things.pth` and `yolov9e-seg.pt`;
there is no automatic download or alternate Python/rasterizer installation.
Two earlier wrapper failures (spawn alias; cleaned-camera export) are retained
as failed attempts, not algorithm results. The failed200-step attempt's
trajectory is historical and not substituted for the successful50-step run.
Export/save/load/render smoke and full successful native140 run are retained.

`./scripts/activate.sh` passes131 tests including real CUDA checks. RED→GREEN
regressions cover background, mapper-only depth input, common validation IDs,
DSSIM mask/depth gradient and backward U sampling. One fresh read-only reviewer
found no critical/important implementation issues. An evaluator CLI caveat is
documented: pass `--rectify-depth` consistently; it does not inherit the mapper
override. Larger N×T, dynamic GT/start-stop/occlusion, full/multi-seed and live
motion-observation scheduling are not accepted from this prefix.

## Next implementation boundary

1. Preserve the clean DROID tracker and original U/affine/DINO/local BA. A
   mapping replay cannot establish tracking improvement or causal coverage.
2. Add delayed motion observations only after explicitly obtaining non-keyframe
   estimated poses from a read-only, versioned frontend snapshot; record pose
   availability and map age. Do not run scratch BA against mutable shared video
   state from the mapper. Final saved poses/U in this study are not that solution.
3. Replace fixed stride only after validating an observation trigger based on
   motion residual/direction change, visibility and measured depth. Bound both
   extra RAFT work and nodes×dynamic rows; keep disjoint validation IDs.
4. Close remaining static/depth quality gaps using controlled fixed-start forks,
   then validate complete sequences/seeds and equal time budgets. Separate native
   tracking accuracy, map-camera accuracy and rendered-image metrics. Retain
   before/final refinement separately; independent surface/dynamic GT remains
   necessary. FastGS-style allocation or EDGS-style births should be separate
   mechanisms after this, not attributed to the successful time-observation change.

## Completed fixed-start refinement controls

Both1500-step forks restore exactly the same dense50 pre-refinement Gaussian
and offset tensors, Adam states, cameras and sampling state. All1500 selected
10-view lists are identical. One fork changes only isotropy10→1. Contracts
are retained in `fork_start_contract.json`; these are controlled fixed-map
refinements, not new live SLAM runs.

| Final system on the same59 validation inputs | Masked PSNR dB | Full PSNR dB | SSIM | Raw depth m | Expected depth m |
|---|---:|---:|---:|---:|---:|
| Original Flow4D,10 views/refine step |29.153|26.643|.91327|.04327|.08806|
| Dense50,10 views/refine step, isotropy10 |29.732|27.586|.90471|.04670|.05860|
| Dense50,10 views/refine step, isotropy1 |29.872|27.763|.90717|.04547|.05637|

The best candidate gains .718dB masked and1.120dB full RGB over actual native
Flow4D. Raw canonical PSNR also gains .718dB because both final stages train
raw RGB; this final gain is not an exposure-correction reporting artifact.
SSIM remains .00610 lower, raw depth5.1% worse, expected depth36.0% better.
Do not call it uniformly better geometry or complete reconstruction acceptance.
Within the same-start10-view pair, isotropy1 improves RGB, SSIM and both depth
metrics over isotropy10; this supports a pilot shape-constraint benefit.

Each fork records30000 RGB-D renders,29572 flow renders and126 RAFT calls
(checkpoint reload starts a cold CPU flow cache). Refinement work427.67/436.21s,
complete fork434.32/443.86s, Torch peak1286.30MiB. This is higher memory/work
than3-view refinement; source native10-view work and resolution still differ.
Full mapping plus preparation plus best fork is about719s **before separate
tracking and output overhead**, not a measured end-to-end live speedup. Source
native complete943.82s includes its own tracking/output; keep these meanings
separate. Long-sequence memory remains nodes×dynamic rows, not bounded.

Reproduce the best fixed-start refinement from a fresh dense50 map:

```bash
python scripts/refine_flow4d.py --checkpoint Outputs/new_dense_map/flow4d/before_refine.pt \
  --source-run Outputs/your_tracking_run/bonn_balloon --output Outputs/new_refine \
  --device cuda:0 --iterations 1500 --seed 43 --view-limit 10 --isotropic-weight 1
```

Use `offline_dense50.yaml` for that map, and include both original and all extra
map nodes when freezing validation IDs. Never substitute training metrics for
the59-frame reports above. Additional trials tuned this validation set; an
independent sequence/seed is required for final superiority acceptance.

`common_summary.json` retains all stages; `frame96_selected.png` and
`common_curves_final.png` add the final candidate without replacing earlier
images. The portable native-reference driver also completes a3-input full
spawn/export/refine smoke in65.0s; it does not modify reference source files.
