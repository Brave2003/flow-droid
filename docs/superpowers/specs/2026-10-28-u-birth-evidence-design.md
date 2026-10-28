# Backend effective motion mask from measured non-rigid evidence

Status: proposed for independent review. Branch starts from validated baseline
`c8a63fb918d9a8951a74d15c8efc0175165a826d`. This is one experimental mechanism,
not a default change or a claim that U is a ground-truth motion mask.

## Goal and boundaries

Define backend-only `effective_static = u_static & ~e_nonrigid`, where U is
the unmodified frontend mask and E is independently supported measured
non-rigid evidence. All backend consumers see this same effective mask: birth,
RGB/depth, alpha BCE, flow supervision and refinement. Existing U-dynamic
pixels remain dynamic and unknown evidence falls back to U. This unified mask
is required because the original BCE and flow losses also consume
`camera.motion_mask`; changing birth flags alone would contradict training.
The frontend's U values, BA weights and tracking are untouched. First-node
behavior remains the baseline. Do not relabel previously created Gaussians or
add a detector, network or map-to-tracker feedback. Existing sampling and loss
algorithms, optimization schedule and temporal model are unchanged, but the
number/identity of points sampled can naturally differ because the effective
mask changes insertion and dynamic sampling inputs; this is an intentional
downstream effect, not an equal-sample control.

## Available information and ordering

The backend's `_new_node`/`_insert` already use `FlowCamera.generate_flow` for
current and closest previous mapped camera; `flow_cache[(current, previous)]`
contains both RAFT directions. Only reuse an existing cached pair: a missing
pair makes every evidence result unknown; never call RAFT to fill the cache.
The CPU-stored cache is in pixel units: entry `[0]` is past→current and
entry `[1]` is current→past. Synthetic tests must verify both directions. If
using the returned normalized flows, invert its exact `2/W, 2/H` conversion
before geometry. Evidence is evaluated once on each new observation, outside optimizer
iterations, and can be refreshed on pose revision as described below. Poses are the available mapping snapshots, not
final-filled or GT poses. `camera.depth` and previous `camera.depth` contain
the sanitized original measured depth from `step`; the mutable birth-depth
copy, current map geometry and nearest-neighbor-filled depth are not evidence.
The first node has no pair and retains baseline labels.

## Three evidence states

1. **Unknown:** current measured depth is nonfinite or invalid; forward or
   reverse correspondence is missing/nonfinite/outside the image; a sampled
   previous measured depth lacks valid supporting pixels or crosses an
   observed depth discontinuity; or current-to-previous flow fails the
   bidirectional consistency check. Unknown never changes a label.
2. **Reliable but not demonstrated non-rigid:** bidirectional flow and both
   measured depths support a correspondence, but its 3D world displacement is
   within the predeclared metric tolerance. Keep the baseline label. The
   `reliable_rigid` event field means this thresholded outcome only; it is not
   proof of rigid or static motion.
3. **Reliable and non-rigid:** after the same visibility checks, use camera
   intrinsics and the two available W2C poses to unproject current and
   flow-matched previous measured pixels into the same world frame. Promote
   low-U baseline-static birth points if the measured 3D displacement exceeds
   `0.03 m + 0.01 * depth` (existing geometry depth tolerance), and either
   the rigid-predicted image correspondence residual exceeds `1.5 px` (the
   existing forward/backward tolerance) or the previous-frame measured Z
   differs from the rigid-predicted previous-frame Z by more than that metric
   tolerance. The Z clause preserves observable axial motion even when image
   displacement is small. These are fixed engineering thresholds, not fitted
   using GT or final evaluation.

Use `depth = max(current measured Z, matched previous measured Z)` in every
metric tolerance above. Require valid local measured-depth support in both
frames. A static rigid prediction with nonfinite or nonpositive Z or outside
the previous image is unknown, not evidence of large motion.

Check visibility from the *observed* correspondence, not by requiring its depth
to match a static prediction: that would discard real axial object motion.
Require all four bilinear depth-support pixels to be finite and valid; reject
support whose local measured depth spread exceeds `0.03 m + 0.01 * depth` to
avoid interpolating across observed boundaries. Forward/backward consistency
is at most 1.5 px. These checks cannot prove absence of occlusion; all failures
stay unknown. No sensor depth or camera pose is filled to create evidence.

## Mask lifecycle, causal provenance and audit

At first node set E empty. For subsequent nodes, calculate E immediately after `_insert`'s existing
`generate_flow` call has populated the pair and before `insertion_mask` and
sampling. This ordering also works when `_new_node` did not populate a cache
because no dynamic Gaussians existed, and never adds a RAFT invocation. Use
only the current and prior-node original measured depths and W2C transforms
available at that observation's mapping snapshot. Apply `effective_static`
before any existing insertion/new-mask and Gaussian-sampling logic, and make
it the `camera.motion_mask` used by every existing backend loss and refinement.
E can only turn U-static pixels dynamic; U-dynamic pixels are never demoted.
There is no mutation of U or relabeling of older Gaussians. Save the anchor
node ID, causal availability timestamp and source pose versions alongside
`u_static`, E, and effective mask in each backend camera. If the existing pair
is absent, do not call RAFT: E is empty and the effective mask is just U.

When the frontend revises U, replace only stored `u_static`, then recombine
with E; direct assignments of `camera.motion_mask=static_motion_mask(...)` in
both keyframe and additional-observation revision paths must route through this
combination instead. After all relevant old node poses are revised from one
available mapping snapshot, refresh E for affected existing current/anchor
pairs from their stored measured depths and already cached flows. Recompute at
most once per affected pair per snapshot, never inside an optimizer iteration;
if cache/depth/pose is unavailable, discard stale E and fall back to current U.
The refreshed E changes only mask supervision going forward, not already born
Gaussian labels. Record original and refresh snapshot availability and anchor
IDs, refreshed/unknown pixel counts and computation time. Revision-related
cost and memory must be measured, not assumed negligible; if it is too high,
stop for review rather than silently freezing stale evidence.

Checkpoint camera serialization already retains tensor-valued camera fields;
explicitly test that U/E/effective masks, anchor and pose-version metadata are
saved and restored, and that loading a pre-feature checkpoint with the option
off retains old behavior. Refinement must use the saved effective mask and not
recompute evidence from final-filled poses or absent flow. Validate exact
mask restoration and default-off compatibility; reject unsupported option
changes when loading rather than relabeling a checkpoint. Log eligible and
promotion counts, three-state counts, time, dynamic parameters/offset bytes and
existing flow-call counts. Count absence of extra RAFT, not merely wall time.

## Verification before any GPU experiment

CPU synthetic cases: static scene with identity and moving camera; object XY
and axial Z motion; invalid/missing depth; NaN/out-of-bounds flow; failed
bidirectional checks; detectable depth-boundary or forward/backward failures (not complete occlusion detection); first node/no
cached pair; existing dynamic labels remain; original measured versus filled
depth isolation; U and relative-pose revisions; checkpoint/refine mask round
trip. Check sampling algorithm is unchanged while permitting changed candidate
count/random consumption due to the effective mask. Exercise pixel/grid
conventions and exact cached flow directions. A GPU lifecycle test must verify
state/offset/GMM alignment and cached-pair reuse without an extra flow call,
then the source/config patch and test results require independent review. Only after review and separately scheduled resources may the paired
live control/candidate and common-heldout evaluations run.
