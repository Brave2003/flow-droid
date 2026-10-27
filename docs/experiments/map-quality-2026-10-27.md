# Mapping quality study — 2026-10-27

## Protocol and decision

No new default is accepted. Training RGB gains alone did not establish a
held-out reconstruction gain. All trials retain the original Flow4D dynamic
offset/GMM, flow supervision, measured RGB-D and DROID-W frontend. There is no
map feedback, GT pose supervision, loop closure or global BA.

Source: `Outputs/flow4d_reliable_sensor_causal_final_20261027/bonn_balloon`;
140 inputs,18 final-DROID map nodes, seed43. Budget:1050 initialization,
17×50 mapping and1500 refinement steps. Birth selection has a local seed43;
CUDA accumulation/densification is not bitwise deterministic. First birth
samples agree, but four-arm topology and final counts differ. These initial
arms are exploratory, not exact-start attribution.

All numbers below are means of per-frame metrics. Training masked PSNR follows
the source's positive-RGB/valid-depth support. Observed RGB follows the actually
trained image model: online exp(a)*RGB+b; reference refinement raw RGB;
consistent refinement exp(a)*RGB+b. Exposure is never fitted during evaluation.
Raw canonical RGB and observed RGB are separate in the retained JSON.

Held-out evaluation covers all122 inputs absent from temporal/map nodes.
It uses fixed offline-filled DROID poses, linear offset/log-gain/bias
interpolation, endpoint hold and original continuous GMM. These are unseen
mapping inputs evaluated from a final map, not causal predictions, arbitrary
novel views or independent 3D surface accuracy. Depth errors use valid measured
depth. Static/dynamic partitions are uncertainty candidates, not GT semantics.

## Initial independent trials

After refinement:

| Trial | Train observed full PSNR | Held-out observed masked PSNR | Held-out observed full PSNR | Held-out raw depth L1 m | Held-out expected depth L1 m | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Reference/control |31.519|27.421|25.666|.05031|.08187|21,889|
| Persistent online exposure |31.413|27.406|25.592|.05072|.08232|21,141|
| Consistent exposure refinement |32.126|27.490|25.653|.05053|.07263|21,500|
| Isotropic weight1 (default10) |31.920|27.509|25.623|.04879|.07016|20,076|
| Expected depth, corrected gradient |31.209|27.290|25.511|.20745|.05106|20,619|

Weaker isotropy improves both depth measures in this pilot, but held-out RGB
changes are below.1dB. Persistent exposure alone provides no demonstrated gain.
Candidate metrics and RGB errors on invalid-depth pixels are retained perframe;
control's invalid-depth pixels account for64% of training RGB squared error.
Do not describe masked training PSNR35.46dB as full-image or all-input quality.

Control before→after refinement: held-out observed masked PSNR27.274→27.421dB,
full PSNR25.374→25.666dB; raw depth.05396→.05031m, but expected
depth.06048→.08187m. More refinement is not an unconditional geometry gain.

## Same-start refinement forks

Parent: persistent-online-exposure `flow4d/before_refine.pt`,21,141 Gaussians.
All four fork arms have identical initial Gaussian tensors, offsets,
Gaussian/exposure Adam states and cameras. All1500 selected training view lists
agree. Forks restore optimizer groups by **name**, since source runtime group
order differs from `training_setup`. They are not full SLAM resume.

| Refinement | Train observed masked PSNR | Train observed full PSNR | Held-out observed masked PSNR | Held-out observed full PSNR | Held-out raw depth L1 m | Held-out expected depth L1 m |
|---|---:|---:|---:|---:|---:|---:|
| Reference |35.341|30.995|27.410|25.611|.05047|.07894|
| Consistent exposure |35.445|31.565|27.407|25.543|.05022|.07799|
| Expected depth, corrected gradient |35.279|30.932|27.417|25.563|.15930|.05072|
| Isotropic weight1 |35.759|32.422|27.511|25.688|.04926|.08032|

Consistent exposure improves training full RGB by.57dB, but does not improve
held-out RGB. It remains opt-in, without a generalization claim. The reference
fork and original persistent-exposure run differ numerically despite the same
nominal budget; CUDA/RAFT nondeterminism remains and bitwise replay is not
claimed. Only the fork-to-fork equal-start evidence supports attribution.

Weaker isotropy during refinement adds1.43dB training full RGB and.102dB
held-out masked RGB. Held-out raw depth improves2.4%, while expected depth
worsens1.7%. Unlike the independent full mapping trial, this does not establish
consistent geometry improvement; keep the option experimental. Coverage remains
reasonable (training low-alpha support.78%), unlike expected-depth supervision.

## Depth supervision finding

The native rasterizer returns accumulated depth `sum(T*alpha*z)` and coverage
`sum(T*alpha)`. Reference depth loss compares the first value directly against
sensor depth. The expected-depth trial divides by coverage consistently in
RGB-D loss and insertion checks. Optical-flow rendering is unchanged.

The pinned extension accepts but ignores `grad_out_opacity`. Initial runs
`flow4d_quality_{expected_depth,fork_expected}_20261027` were stopped and marked
`invalid_experiment.json`; none of their metrics is admissible evidence. The
corrected mode adds a white-RGB-over-black pass and routes coverage derivatives
through RGB backward, preserving native forward alpha. A real CUDA single-ray
test verifies the expected z gradient and zero opacity gradient for fixed depth.
The native package/environment is unchanged. Extra render cost is explicit.

In the corrected equal-start fork, expected-depth L1 improves, but raw depth
error increases and training valid pixels with alpha<.9 rise to14.19%.
This exposes a coverage/depth tradeoff; the change is not accepted as improved
surface geometry. Neither depth convention alone is a complete geometry test.
The independent corrected full replay likewise has19.03% low-opacity support
and20,619 Gaussians; do not promote it based on normalized depth alone.

## Localization, artifacts and limits

All mapping cameras are fixed and identical:18-node SE(3) ATE .020214m,
consecutive-node translation RPE .022386m, rotation RPE .437598deg. Held-out
offline-filled poses have ATE .017282m; this different subset is not a
tracking comparison. No localization gain is claimed. The earlier causal
tracking journal is separate and remains subject to its coverage/RPE caveats.

Estimated-keyframe camera interpolation (linear position/SO(3) interpolation,
future nodes allowed) was tested diagnostically with the same control map:
held-out masked PSNR23.866dB versus27.421dB using offline-filled poses.
ATE.018145m versus.017282m. Simple camera interpolation does not close the
train/held-out gap; this is not a causal tracking method or a GT-pose oracle.

Artifacts are under `Outputs/flow4d_quality_<arm>_20261027/bonn_balloon/`:
effective config, input-video hash, source hashes, before/final tensors and
optimizer states, per-node mapping journal, per-iteration refinement view IDs,
static/dynamic/joint/observed renders and depth/coverage arrays, paired camera
ATE/RPE, per-frame held-out metrics and manifests. `fork_*` directories have
parent hashes and `fork_start.pt`. Diagnostic code/results are retained under
`Outputs/flow4d_quality_diagnostics_20261027/`. These generated outputs are
git-ignored; historical experiments are not rewritten.
That directory includes `summary.json`, `heldout_curves.png`/`.pdf`, per-frame
CSV, same-start tensor/optimizer/view-order validation, a camera-validation
record and retained console/test/activation logs. `summarize.py` recomputes the
summary and curves without fitting any model.

Wall time and Torch peak memory are retained in manifests. External jobs share
the machine, so no speed improvement is claimed. This is one short sequence
and seed, not full-sequence/multiple-seed acceptance. Baseline Flow4D and clean
DROID-W matched comparisons, dynamic GT/start-stop/occlusion and independent
surface evaluation remain outstanding.

Verification:103 tests pass with CUDA tests executed. The fresh read-only review
identified a stage-relabel risk in checkpoint overrides; a CPU regression first
failed, then passed after refined image-model changes were rejected before
loading CUDA. Evaluation-only optimization/save attempts and unknown-stage
archives are also rejected. Activation and final artifact checks are recorded
with the workspace source lock.

## Next work

Prioritize temporal reconstruction/visibility and depth-coverage consistency
over additional time parameters or stacked densification methods. Diagnose
held-out errors against distance from a map node and dynamic boundaries; test
new temporal-node sampling at fixed optimization cost. Any coverage-aware depth
trial must constrain coverage and use correct gradients. Recheck both depth
conventions, RGB and actual camera ATE before adoption. Only after a repeatable
held-out gain should longer/multiple-seed runs and FastGS/EDGS/ConeGS-inspired
allocation trials begin.
