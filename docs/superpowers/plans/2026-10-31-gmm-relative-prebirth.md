# GMM relative prebirth pose experiment

> **For agentic workers:** execute with Terra xhigh subagents; root owns design and review. Use verification-before-completion for every result claim.

**Goal:** test whether a causal relative-motion prior reduces the pose and reconstruction regressions caused by unconstrained prebirth camera fitting.

**Architecture:** retain one GMM runtime and automatic final refinement. Add one optional relative-motion term to the existing prebirth camera objective; do not change its RGB-D renderer, masks, optimizer, bounds or iteration count. The DROID trajectory remains an independent, one-way source.

**Tech stack:** existing PyTorch, native pose rasterizer, dedicated flow-droid environment.

**Spec:** the user-authorized GMM pose research and repository AGENTS.md; this plan specifies the prospective single-mechanism experiment.

## Constraints and evidence

- Physical GPU 1 and GPU 2 only; at most one owned CUDA task per card. No task on 0 or 3 and no interference with other users.
- Execution agents use GPT-6.1 Terra xhigh. Preserve the current isolated worktree and old results.
- Keep local DROID BA and the upstream uncertainty/affine/DINO policy unchanged. No loop/global/final BA or map-to-tracker feedback.
- First mapping node remains anchored. No future map, GT, future poses or frozen frontend prefix in optimization.
- Depth-gradient and exposure diagnostics already show that reducing render loss does not establish improved pose accuracy. Their changes are excluded from this experiment.
- The two-point final-map depth diagnostic has weak, non-smooth alpha gradients. Its quotient proxy is not accepted as a production fix. Preserve the RED reproduction under ignored review artifacts, not as failing first-party tests or an alleged fix.
- Dynamic covariance rebase inconsistency is a separate unresolved issue; do not bundle a geometry change into this comparison.

## Definition

Let S_i and S_j be current DROID world-to-camera source poses of the incoming camera and the latest existing mapping node. Let A_j be that node's current active mapping pose. Construct the causal prediction

`P_i = (S_i @ inverse(S_j)) @ A_j`.

For the current incremental camera candidate `A_i = SE3_exp([rho, theta]) @ camera.w2c`, use `E = A_i @ inverse(P_i)`. Add

`L_relative = 0.5 * (sum((E[:3,3] / 0.005)^2) + sum((E[:3,:3] - I)^2) / (2 * 0.005^2))`.

The rotation chordal residual is smooth at identity and approximates the squared rotation angle for small corrections. Both scales reuse the existing per-step bounds: 5 mm and 5 mrad. They are fixed before seeing experiment outcomes. Prior weight is exactly 1 in the candidate, 0 in control. No parameter sweep or GT-based selection.

New option: `mapping.flow4d.prebirth_pose_relative_prior_weight`, finite nonnegative number, default 0. Missing previous node falls back to the existing first-node behavior; invalid input configuration fails before CUDA initialization. Source and previous active poses are detached. The candidate uses the current delta tensors so the prior's derivative is present even though the native renderer's delta arguments are backward-only proxies.

## Review focus

- A common world SE(3) gauge change leaves the prior value unchanged.
- Source and active poses may differ; the prediction transports the previous correction instead of using an absolute source-pose pullback.
- The previous camera, map, offsets, optimizer state and source trajectory are never optimized or mutated by prebirth.
- Zero prior weight preserves the existing objective and avoids extra state or behavior changes.
- Best-pose selection and journal components use the combined objective consistently; log RGB-D and prior terms separately.

## Task 1: restore default GMM and preserve diagnostics

- [ ] Review and commit only the existing GMM default config, inheritance tests and execution README changes in DROID-W. Historical Fourier controls stay explicit and reproducible.
- [ ] Move the intentionally failing quotient reproduction into ignored review artifacts with its RED output. Do not edit expected numbers to claim a fix.
- [ ] Run the full pure-CPU suite and record CUDA skips honestly.

## Task 2: implement the optional relative term

Files: `src/flow_droid/mapping/prebirth_pose.py`, `src/flow_droid/mapping/flow4d_backend.py`, `src/flow_droid/mapping/u2d_runtime.py` for early configuration validation, `tests/test_prebirth_relative_prior.py`, and three new configs under `configs/flow_droid/gmm_relative_pose_20261031/`.

- [x] Write CPU tests first for the prediction/composition, gauge invariance, finite-difference gradients, zero-weight equivalence, invalid weights and map/source/previous-camera invariance.
- [x] Add the minimal relative residual, causal backend prediction and journal fields. Preserve all existing boundaries.
- [x] Add explicit GMM pose0, legacy pose15 and relative pose15 configs. They inherit the same Sync2 suite config, final4500/iso0 and source policy; only the two named pose options differ.
- [x] Have the other Terra agent review the diff and run full CPU validation before sealing source. The CPU suite ran 295 tests, with 39 CUDA-dependent skips; native CUDA verification remains part of Task 3.

## Task 3: causal matched CUDA experiment

- [ ] Seal commit, diff/source identifiers, native extension/environment and resolved configs before launching. Do not change tracked runtime while runs are active.
- [ ] First run paired 160-frame legacy/relative smoke, seed43, normal online1050/50 and automatic final20/iso0. GPU1 control and GPU2 candidate, one task per card. This is a completion/numerical gate, not a quality selection gate.
- [ ] On successful finite smoke, run both full358-frame arms, seed43, normal online1050/50 and automatic final4500/iso0 in fresh output directories. A fresh pose0 control follows on a freed authorized card if exact matched current-source quality comparison requires it.
- [ ] Retain source and active trajectories, per-node prebirth journals, timings/work, memory, checkpoints and refine manifests. Preserve failures and explicit exit codes.
- [ ] Evaluate own and common pose0 source cameras; report all frames and common nontraining frames separately, with the same rendering/depth definitions as prior work. Report SE(3), scale-1 offline-filled source ATE and saved-node active ATE separately. No GT enters training or parameter selection.

## Acceptance

Implementation correctness does not imply a successful research hypothesis. Report candidate versus legacy and pose0, including negative or mixed results, extra time and memory, and the single-sequence/single-seed limitation. Keep prior weight 0 and prebirth iterations 0 in the default suite unless stronger validation supports enabling them. Do not claim the right-edge dynamic artifact or lifecycle issue is fixed.
