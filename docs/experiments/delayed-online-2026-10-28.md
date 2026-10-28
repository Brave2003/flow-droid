# Delayed online motion observations — 2026-10-28

## Scope and decision

This implements the live integration left pending by `joint-target-2026-10-28.md`.
140 Bonn balloon inputs, seed43; original DROID learned prior/U/affine/DINO/local
BA, no map feedback, loop/global BA or GT runtime fitting. Extra map observations
now obtain poses from **runtime snapshots**, not a saved final trajectory.
The original Flow4D shared static/dynamic map, RGB-D/flow optimization and GMM
remain. Prior memory/Fourier options remain available; this trial uses GMM.
No original default is promoted based on one prefix/seed.

The native DROID filler runs motion-only local solves on a compact **owned**
DepthVideo clone. Tracker synchronizes its GPU before publication; mapper copies
while tracker waits for ACK, completes copies, then acknowledges and solves.
It copies source features/U/affine and uses frozen DROID weights on the mapping
GPU; it does not run another DINO or uncertainty predictor. A public owned-only
`estimate_intermediate` helper preserves the original filler defaults.

Original keyframe registry and delayed queue stay intact. Stride3 observations
strictly between observed keyframes use measured RGB-D and current-to-past
RAFT-warped source U. Historical extra cameras follow interpolated SE(3)
endpoint corrections from immutable original anchors; U is refreshed from the
current source snapshot. Corrections do not accumulate on already-corrected poses.

## Runtime evidence and limits

Run: `Outputs/delayed_online_gpu23_20261028/bonn_balloon`. 18 original keyframes,
45 additional observations,63 map nodes. Completion records are unique and
chronological. All referenced/input frames precede or equal their recorded
availability frontier; runtime frontiers in this prefix are128,137,139.
Additional pose/U preparation takes7.65s. Runtime never reads an estimated
final trajectory; final filled poses are used only for rendering evaluation.

This is **delayed online mapping**, not zero-lag tracking or real-time acceptance.
The inherited12-keyframe warmup plus5-keyframe queue yields median/max node
delay61/128 input frames in this short prefix. These are availability delays,
not wall-clock latency bounds. The final stride candidate139 has no right
bracket and is skipped; EOS journal records the138–139 tail. When the camera
stops producing keyframes, extra motion observations also wait. Independent
motion-triggered observations/past-only private solves remain future work.

`flow4d/observations.jsonl` records starts/completion/failure, W2C, references,
available frame, delay and extra pose/U cost. `observation_selection.jsonl`
covers all140 inputs, marking keyframe/additional/not_mapped. Original
`mapping.jsonl`/`optimization.jsonl`/`refinement.jsonl` and stage checkpoints
remain. Run source hashes, tracked patch and exact new-module copies are
retained under the output root. A final logging-only fix covers input/camera
failures and removes duplicate terminal failures; the optimization path is unchanged.

## Localization

SE(3), no scale fitting, same registered camera GT; full140 **offline-filled**
poses and18 original keyframes. No causal full-frame trajectory is claimed.

| Actual live run | Full ATE m | Translation RPE m |
|---|---:|---:|
| Clean DROID control from preceding study |.04051997|.01008731|
| Current matched profile, extras disabled |.04052143|.01008777|
| Current online extras |.04052031|.01009014|

The tiny differences support unchanged frontend accuracy in this prefix.
Private-solver CUDA regression additionally compares every live video tensor
and counter exactly before/after solving. It also tests common translation and
differential rotation corrections. Full-sequence/multiple-seed acceptance is pending.

## Reconstruction

Primary comparison uses **all60 common non-training inputs** for the current
online/native systems, including139. IDs exclude the union of native28 and
online63 nodes; the control18 nodes are a subset. This differs from the prior
historical59-frame protocol, which excluded139 because the offline64-node
candidate trained on it. Both protocols/results remain; no old result is replaced.

Each map renders with its own estimated final camera trajectory. Shared384x512
RGB/calibration, explicitly rectified reference depth, valid RGB-D masked PSNR,
full RGB PSNR, raw/expected depth and no evaluation-time fitting. Native source
still uses its original white background, YOLO and tracker. Native/DROID input
associations and GT convention differences were verified in the preceding report.

| System/stage, common60 | Masked PSNR dB | Full PSNR dB | SSIM | Raw depth m | Expected depth m |
|---|---:|---:|---:|---:|---:|
| Live control18×50, before |26.006|24.496|.84770|.06495|.06775|
| Live extras63×50, before |28.200|26.005|.87564|.04919|.05202|
| Native Flow4D, before |27.861|25.697|.89917|.04670|.05274|
| Native Flow4D,1500 refine steps/10 views |29.013|26.537|.91207|.04365|.08830|
| Live extras,1500 refine steps/10 views |29.597|27.571|.90278|.04590|.06047|
| Live-map fork,10 views/isotropy1 |29.728|27.739|.90534|.04515|.06040|

The best pilot gains .715dB masked and1.202dB full RGB over actual native
Flow4D. Final raw/observed RGB coincide, so the gain is not an exposure reporting
artifact. SSIM remains .00674 lower and raw depth3.45% worse, while expected
depth31.6% better. This is not uniform geometry superiority or independent
surface/dynamic-GT acceptance. Metrics are final-map synthesis of unseen mapping
inputs, not arbitrary new-view generalization. Validation guided these trials;
independent sequences/seeds remain necessary.

Historical59 results: native29.153dB, actual online29.694, online-map isotropy1
fork29.828. Extra-node preparation using final versus actual online poses gives
similar pilot quality, but these are different runs, not bitwise equivalence.

The weak-isotropy variant is a fixed-map refinement fork of the online
`before_refine.pt`; optimizer/cameras are restored. Its RNG is reseeded43, so
view lists differ from the uninterrupted online refinement. Do not attribute
their .131dB difference solely to isotropy; the preceding offline equal-start,
equal-view pair supplies the controlled shape-constraint evidence.

## Work, memory and GPU constraints

Control map:58.00s,22,621 Gaussians,333MiB mapper Torch peak. Online extras:
203.79s,25,411 Gaussians,474MiB map peak, plus7.65s extra pose/U preparation.
Original18-node control has1900 initialization/map updates, extra-node run4150;
this live comparison is **not equal total compute**. Earlier fixed-pose equal-
update evidence remains in the preceding study. Uninterrupted online refinement
takes333.95s and1179MiB mapper Torch peak; full launcher run591.15s. Isotropy1
fixed-map fork takes335.49s including evaluation,1270MiB peak. Separate fork
cost is not added to uninterrupted-run timing as if both refine stages were required.

Only physical GPUs2/3 were used after the user restriction. `CUDA_VISIBLE_DEVICES=2,3`
maps frontend to logical0 and mapper to logical1. A two-second aggregate card
occupancy monitor stops only the launched process group if either card exceeds50%.
Recorded card maxima: online9364/1769MiB, control11094/993MiB, fork573/1977MiB
(GPU2/GPU3), each below12282MiB on24564MiB cards. These are sampled total-card
occupancies, distinct from Torch peaks and not claims about sub-sample transients.
Outputs retain every sample and launcher exit status; successful runs exit0
without a threshold stop. The native prior baseline used a different allocation/
resolution; no matched end-to-end speedup or live deadline claim is made.

The intentionally interrupted earlier run is retained under
`Outputs/delayed_online_20261028` with `interruption.json`, not an algorithm
failure/result. The first fork launcher wrote logs into the requested fresh
refine directory and was correctly refused before optimization; its exit2 is
retained. Successful retry separates launcher files from `run/` outputs.

## Reproduction and verification

```bash
CUDA_VISIBLE_DEVICES=2,3 python run.py \
  --config configs/flow_droid/delayed_observations.yaml --seed 43 --max-frames 140 \
  --output Outputs/new_delayed
# Same online map, optional weaker shape constraint only in final refinement:
CUDA_VISIBLE_DEVICES=2,3 python scripts/refine_flow4d.py \
  --checkpoint Outputs/new_delayed/bonn_balloon/flow4d/before_refine.pt \
  --source-run Outputs/new_delayed/bonn_balloon --output Outputs/new_shape_fork \
  --device cuda:1 --iterations 1500 --seed 43 --view-limit 10 --isotropic-weight 1
```

Check card occupancy before running; the local experiment monitor is an output
artifact, not installed as a new scheduler. Use `delayed_control.yaml` for the
matched extras-disabled/pre-refinement control. Evaluation uses explicit shared
IDs, source cameras and `--rectify-depth`; its manifests retain source provenance.

136 tests and workspace activation pass, including native CUDA ownership,
queue boundaries, publisher synchronization, pose corrections and injected input
failure logging. Fresh read-only review found no blocking correctness issue;
its logging findings were fixed with an observed RED→GREEN regression. Defaults
retain stride0; pending work is camera-stop/tail scheduling, latency/work bounds,
independent dynamic/surface metrics and full-sequence/multiple-seed validation.
