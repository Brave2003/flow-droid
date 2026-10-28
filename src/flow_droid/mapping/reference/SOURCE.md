# Flow4DGS reference backend

Pinned source: Flow4DGS-SLAM @ ecb4e94c4a3dc3b06430bfb73c528393b3403178.
Original copyright/license headers are retained; see upstream LICENSE.md.

Model, renderer and utility arithmetic comes from the original source, with
the explicit compatibility fixes below. Imports are namespaced; MLP-only
imports are omitted and MLP is rejected. Mapping, initialization, refinement,
insertion-mask, depth-fill, RGB-D lifting, flow-offset and KNN methods are
extracted from BackEnd without its frontend/process shell.
The adapter supplies the selected window once (prevents a second inconsistent
selection); refinement count is explicit rather than a hidden hardcoded 1500.
A last_loss scalar records the original objective without changing gradients.
Pose optimization is disabled by pose_window=0; exposure remains trainable.

Compatibility fixes and integration boundaries:

- Three-neighbor scale initialization needs >=4 samples. For 2–3 points use
  available pairwise neighbors; for one point use its calibrated pixel depth
  footprint; zero points yield empty arrays. This prevents inf scale and CUDA
  illegal memory access after coverage leaves a singleton birth.
- Dynamic pruning now accepts an empty survivor mask and replaces ALL offset,
  GMM, rotation and Adam rows with correctly shaped empty tensors. Upstream
  skipped replacement when the last dynamic Gaussian was removed.
- Camera images and flow archives reside on CPU; insertion visualization input
  explicitly moves images to the mapping device. Runtime pixel grids use the
  actual calibrated resolution instead of the original hardcoded 640x480.
- Original apply_flow_offset depth consistency (.3 m), motion limits, 16-neighbor
  radius .2 KNN smoothing and backward-flow insertion/depth-fill are restored.
  No stricter FB/depth gate is added to the rendered flow objective.
- Original backend.run's previous-offset dynamic mask alpha filter is retained
  before insertion_mask. Birth sampling/scales/SH/.5 opacity are original.
  The first RGB-D cloud assigns dynamic flags directly from U, instead of
  duplicating a semantic-only delayed dynamic cloud at dystart=32.
- Historical DROID poses/U update cameras one-way. Birth-anchor Gaussian changes
  compensate other time offsets before updating the observed node, avoiding
  repeated common-gauge correction. No map state is sent to DROID BA.
- Original spatial LR scale and camera extent are both 6, including scaled
  densification/pruning extents. GMM uses frame/nframes, not seconds/300.
- Metrics with no valid depth support are null, not NaN/zero. Checkpoints save
  before evaluation, and before/after refinement remain separate artifacts.
- Source hashes are captured at backend construction, never inferred from
  source files after a long run. Full process recovery is not implemented;
  the saved tensor/optimizer archive is a reconstruction checkpoint.

Opt-in quality experiments (not compatibility fixes; defaults retain source):

- `online_dssim_weight` adds auxiliary structural RGB supervision to online
  RGB-D loss, after the existing exposure transform and visibility/motion
  support mask. It reuses the current render and leaves depth/flow terms intact.
  Default0 preserves source arithmetic. The .2 pilot improves RGB/SSIM but
  worsens depth and memory; it is not promoted as a general quality default.
- `sampling_seed`: a per-model NumPy generator controls uniform and stratified
  point selection. Unseeded sampling retains the source path. CUDA accumulation
  and topology are still nondeterministic.
- `persistent_exposure`: retain online Adam moments across window changes,
  anchor the first camera and clear gradients of historical cameras each step.
  `refine_exposure` also uses the online image-formation model during refinement.
- `isotropic_weight` replaces the hardcoded map/refine weight10; default10.
- `geometry_depth: expected` normalizes accumulated depth by coverage for RGB-D
  loss and insertion depth checks, but leaves optical-flow rendering unchanged.
  The pinned native rasterizer ignores opacity-output gradients. This mode
  therefore adds a white-RGB-over-black pass through the supported RGB backward
  and preserves the native forward opacity value. It costs an extra training
  render. The native package is unchanged; real CUDA gradient tests cover it.
- Per-step refinement journals and stage-aware raw/observed diagnostics do not
  add supervision. Saved maps include exposure optimizer state and an explicit
  refinement stage; loading supports evaluation or fixed-map refinement only.

Evidence and limitations: `docs/experiments/map-quality-2026-10-27.md`.

Online efficiency experiments (all independently optional):

- Fourier opacity modulation and SO(3) residuals replace GMM when selected;
  position offsets remain original. Fixed frame/nframes time, explicit birth
  gates and strict rows. Birth/clone/split/prune and named Adam/checkpoint paths
  carry all Fourier fields. Default GMM is unchanged. K=2 has20 trainable time
  scalars per dynamic Gaussian, K=3 has28; source GMM K=3 has25 (birth excluded).
- Efficient-SLAM memory practices: offset mapping may release its graph after
  one backward, flow rendering avoids unused viewspace-gradient retention and
  detached-tensor clones; compatibility camera RGB moves to CPU. Unlike an older
  detach patch, the canonical means3D gradient is preserved. Bounded image/flow
  GPU caches trade memory for uploads and can be disabled independently. The
  existing dynamic-only offset tables still grow with nodes×dynamic Gaussians.
- Hybrid flow uses bidirectional sampled center projections with measured-depth,
  candidate-mask, birth and FB validity; periodic dense source correction stays.
  Rejected/nonfinite rows cannot produce gradients. Optical-flow networks and
  frontend uncertainty remain original.
- Pixel-footprint birth scale and coverage/depth/color-supported insertion
  suppression reuse original insertion renders. Sampled point-to-plane geometry
  and cached local edge-length regularization are separate trials, with normal
  discontinuity and historical birth checks. They are not PGSR/DynOMo ports.
- Rotating view/history limits and a soft mapping-time budget record effective
  work, retain the dynamic stage and dense correction, and preserve source loss
  scale by view-count compensation. CPU minimum work may overshoot the budget;
  this is not a hard real-time scheduler. Full-window visibility pruning is
  incompatible with partial-view scheduling and is explicitly rejected.
- Contribution gating uses center-error observations in multiple visible views,
  protecting unknown/occluded rows and invalidating on topology replacement.
  It is a low-cost proxy, not the FastGS footprint score or a paper reproduction.

Port reference: `efficient-4DGS-SLAM @70940c1` (read-only), files:

- `gaussian_splatting/utils/fourier_time.py`: `0988cc53e9a3d1eee4a15f2b609ba91b183e7fa20a2564b3444d42cb0f656997`
- `gaussian_splatting/scene/gaussian_model.py`: `e1cebd85ffb9bf645db6733fc258e4f3147e75cb48ea3327b57c3cd858d96590`
- `gaussian_splatting/gaussian_renderer/__init__.py`: `1719a11cdcc0c9caa3eb591bbc4e5ea419f20b285e2fffe26e6224a422c7afaa`
- `flow4d/mapping/optimization.py`: `f4893ef8536452b595dd07c1d8f255ff4283d98117520eae2a8f1d9fc387afe3`

Stable axis-angle→quaternion sinc replaces the matrix conversion; silent row
truncation is not ported. Original saturation-prone opacity bias8 and a separate
calibrated bias.4 trial are both retained as explicit options. No model-family
or Fourier-capacity relabelling is allowed when loading a trained checkpoint.

Code-only follow-up (2026-10-28, unverified): `mapping.py` gates the mapping
mask NumPy export on its debug consumer, removes the unused refinement export
and creates the debug directory once per mapping call. Tensor losses and render
calls remain. Surface-oriented static birth is an opt-in adapter in
`../map_geometry.py`/`../flow4d_backend.py`; source dynamic initialization remains
unchanged. See the budgeted-reconstruction plan for pending A/B/C acceptance.

Original file SHA-256:

- `gaussian_splatting/utils/general_utils.py`: `9384805e142147bb6f20b03334e06698d673c19dc8284b08b4bcdf27ec2a0542`
- `gaussian_splatting/utils/graphics_utils.py`: `d6b960f1c231424e1616a66993cc3b2f2c22b44ad22d9e7df89127a7bcdc502c`
- `gaussian_splatting/utils/sh_utils.py`: `7db79c605c1fe474a4bf964233d3afb4c9c35186dc1f2f90fe9ba1bcdbafd72b`
- `gaussian_splatting/utils/system_utils.py`: `8b906d4fe5d7a8dea3ec1b86ab3b512c645ef9ff483c3990612549b0443c3c42`
- `gaussian_splatting/utils/loss_utils.py`: `48e60740060b2bff58cc48b9e8997295298e73d1bfa2385c245a2f12fc1d29ac`
- `gaussian_splatting/scene/gaussian_model.py`: `bf8b47791892431c12804132932b05a46b19a24027f021f719a62038aee36f15`
- `gaussian_splatting/gaussian_renderer/__init__.py`: `0e5e1e638eeeee45082faca55752e9c0b8345560920c6ff96cceda7f7abcd43a`
- `utils/slam_utils.py`: `1f58ad083d9239215c1439a88b360d51c0ea107cedb3076576509af75e9d8344`
- `utils/slam_backend.py`: `1fa90c7354235b3987fa092b35f9c3eb85535c8093a6d894e94d245e75785622`
