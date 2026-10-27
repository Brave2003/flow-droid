# Source / compatibility audit

## 2026-10-27: opt-in mapping quality experiments

These are method experiments, not source-compatibility patches. Defaults retain
the Flow4D loss, exposure optimizer and weight10 isotropy. Optional local birth
sampling, persistent exposure, consistent exposure refinement, weight1 isotropy
and conditional expected-depth supervision are documented in the reference
`SOURCE.md`. The last option needs a differentiable white-RGB coverage pass
because the pinned native extension ignores opacity-output gradients; no native
package or frontend was changed. Optical-flow supervision remains original.

Evaluation distinguishes the actual trained image model from stale exposure
values after raw-RGB refinement. Held-out input frames use interpolated map
offsets/exposure and fixed offline-filled camera poses, without fitting. A saved
map loader restores named optimizer groups/moments for controlled refinement
forks; it rejects unknown image-formation stages and relabelling refined maps.
This is not SLAM resume. See `map-quality-2026-10-27.md` for retained evidence,
invalid-gradient trial exclusions and current non-acceptance of new defaults.

## 2026-10-27: original shared Flow4D backend

Reference: `Flow4DGS-SLAM @ ecb4e94c4a3dc3b06430bfb73c528393b3403178`.
The namespaced source copy, original file hashes, method extraction and exact
compatibility patches are recorded in
[`src/flow_droid/mapping/reference/SOURCE.md`](../../src/flow_droid/mapping/reference/SOURCE.md).

Compatibility changes are distinct from method experiments: relative imports,
offset-only dependency loading, actual-size pixel grids, CPU/GPU input boundary,
finite singleton neighbor scale and empty dynamic survivor handling. The model,
renderer, initialization, mapping, refinement, motion initialization and
insertion arithmetic otherwise come from that pinned reference.

User-authorized method boundary: DROID-W owns poses/2D U, U replaces semantic
motion masks, both map classes use measured RGB-D, backend pose optimization
is disabled and source exposure remains optimized. All static and dynamic map
parameters are optimized together. Original GMM is the reference for later
Fourier/memory ablations. Do not merge the older frozen native-static prototype
into this backend or call its results a reproduction of the shared-map method.

## RGB-D prior experiment — 2026-10-27

Opt-in `tracking.depth_prior: sensor` forwards reader-associated metric depth
through Tracker → MotionFilter → existing DepthVideo prior buffers. Invalid
depth is zero (unconstrained); no GT, YOLO or map-to-tracker feedback is used.
The original DINO/affine/uncertainty model, factor graph and CUDA BA are intact.
Default remains the original learned prior. The monocular network is not
constructed in sensor mode. Native mapping is excluded from this experiment
because it expects saved monocular priors; use tracker-only or Flow4D backend.
Changing prior type is an algorithm experiment, not a compatibility patch.
In sensor mode only, registered depth receives RGB's full-resolution geometric
undistortion with nearest sampling and zero borders before existing resize/crop.
This corrects the old reader's RGB-only rectification for this RGB-D experiment;
the same rectified depth is consumed by its frontend and Flow4D backend.
First exploratory unrectified sensor runs are superseded for acceptance.

## Causal pose / reliable depth experiment — 2026-10-27

`tracking.causal_tracking` adds per-input pose estimation through the existing
filler and MotionFilter features, not a second frontend. It uses two past
keyframes, a temporary slot, motion-only BA and original source uncertainty.
Valid measured source depth is used in sensor mode with estimated fallback;
all source/scratch state is restored. `FactorGraph.update(upsample=True)` gains
an optional postprocessing flag; causal solves set it false to prevent source
depth writeback. Default/keyframe/offline solver and uncertainty behavior stay
unchanged. Global BA/loop remain disabled and map reads original keyframes only.

`sensor_depth_filter: edges` gates frontend prior support by local hole/depth
spread only; backend RGB-D and original motion mask remain unchanged. Journals
and provenance live in observability, solver helpers in tracking, evaluation in
evaluation. Failed single-reference/PnP variants are not live production modes.
