# Delayed online motion observations

> Execute inline using executing-plans and RED→GREEN tests; one final fresh review. Continue on feature/u2d-flow4d, base6b086d9.

**Goal:** Bring extra RGB-D motion observations into the live mapper without final trajectories or writes to frontend state.

**Architecture:** Preserve DROID U/affine/local BA and the delayed keyframe queue. Opt-in stride3 observations use the existing filler on compact private DepthVideo snapshots. Tracker synchronizes before sending; mapper copies references before ACK, then releases it before solving/optimization. Historical extras follow endpoint pose corrections and updated warped U. Existing Flow4D receives every node.

**Alternatives:** Pose interpolation alone omits correspondence refinement; shared scratch is unsafe across processes. Choose native motion-only solves on owned snapshots. No new frontend, predictor, GT runtime fit, loop/global BA, renderer or environment.

## Tasks

- [x] Snapshot/local solver: native CUDA solve leaves every shared tensor/counter unchanged; CPU isolation and future-reference guards; common translation/differential rotation tests pass. Copies finish before ACK.
- [x] Live integration: original queue/default retained,63 chronological nodes/45 extras, runtime availability frontiers128/137/139, median/max delay61/128 frames. Structured node/failure and all-input selection records; immutable-anchor revisions.
- [x] Profiles: map50/refine1500/10 views, original learned frontend and memory/Fourier retained; separate fixed-map isotropy1 refinement. Tail139 explicitly skipped due missing bracket. No default promotion.
- [x] Actual140 control/candidate: ATE .04052143/.04052031m vs clean .04051997m. Common60 including139: final PSNR native29.013, online29.597, online-map isotropy1 fork29.728dB. SSIM/raw depth remain worse than native; expected depth improves. All source/cost/availability/GPU artifacts retained.
- [x] 136 tests/activation, fresh review, logging RED→GREEN fix, immutable evidence and focused commits/recovery update. Full/multiple-seed/live-deadline acceptance remains pending.

## Rulings and remaining work

- Camera-stop motion without new keyframes is not solved by this bracketed implementation. Preserve the limit instead of introducing a second unvalidated pose mode in the same change.
- Fixed source warmup/queue is intentionally retained; input-frame delay is not a wall-time bound. Optimize scheduling separately after quality acceptance.
- Per-node50 iterations is not equal total compute: control1900 updates versus online4150. Report higher work, not a speedup.
- Preserve historical59 validation and add the current all60 common inputs, including untrained139; no prior result is overwritten.
- User GPU constraint: only physical2/3, aggregate50% occupancy guard. Earlier interrupted run and refused fork-wrapper output collision remain separate failure records.

## Review focus

- No shared storage, counter/affine writes or unfinished copy after ACK.
- References/input never exceed arrival frame; delayed localization is distinguished from zero-lag causal tracking.
- Original keyframes appear once, extras strictly inside brackets and chronological.
- Endpoint revisions update extras/U once, with common gauge preserved.
- Existing child-failure supervision surfaces solver failures with frame evidence.
