# Source / compatibility audit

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
