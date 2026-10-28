# Joint localization and reconstruction target

> Execute inline with systematic debugging, RED→GREEN changes and one final read-only review. Existing feature checkout, base b9d5461.

**Goal:** Preserve clean DROID-W localization while improving dynamic reconstruction beyond the Flow4D reference at a recorded compute/memory budget.

**Constraints:** One flow-droid environment/rasterizer; no frontend U/affine/DINO/BA changes, loop/global BA, map feedback or GT runtime poses. Preserve source repos and prior results. Keep Fourier/memory variants available. Do not claim superiority without matched original Flow4D evidence; fixed-pose backend controls are separate from end-to-end baselines.

## Diagnosis and tasks

- [x] Inspect current static/dynamic decomposition at55/92/96/101/125 without fitting. Balloon is in the dynamic map; incorrect intermediate position is not solely static misclassification. Dynamic map also contains background leakage.
- [x] Run fresh clean DROID-W tracker-only140/seed43 with original learned prior; offline-filled ATE.04051997m, matching prior control. No sensor-prior substitution for localization acceptance.
- [x] Record a faithful original Flow4D prefix baseline using pinned read-only source, native YOLO/frontend and actual CLI map budget50, initialization1050/refinement1500. Export actual cameras/map before/after. Full140 RGB/depth filename associations match. Original GT gauge occurs only atframe0. Reconstruction export wrapper failures are retained separately; successful baseline completes.
- [x] Persist background; CUDA RED→GREEN save/load/render. Legacy absent field retains black.
- [x] Evaluate common59 inputs absent from the union of all training nodes,384x512, actual source cameras and explicit common reference depth geometry. Preserve source archives and per-frame reports. Raw/observed RGB and both depth conventions remain separate.
- [x] Test fixed-map offsets from observed-source and rendered-source flow; both lose PSNR on same subset. Do not port them.
- [x] Test full additional offline RGB-D map observations instead:18×90 versus64×25, init1050, same final estimated DROID poses, disjoint76 validation inputs. PSNR26.4247→27.5352dB, depth improves; mapping94.63→112.83s plus10.07s observation preparation. Keep helper/replay entry point, not a second mapper.
- [x] Initial live integration completed in `2026-10-28-delayed-observations.md`: owned native snapshots, no saved trajectory input or shared scratch; actual140 runtime validated. Frame-delay/camera-stop/tail limits are explicit; full-sequence/real-time scheduling remains pending.
- [x] Actual clean-prior joint140 runs preserve tracker control ATE/RPE within numerical tolerance; full offline-filled ATE .04051997 vs .04052152 (control map), .04052071 (rectified), .04052005 (DSSIM). No sensor-prior substitution.
- [x] Compare same59 original/native and candidate inputs before/after refinement. Dense50 before28.304dB vs original27.983, but SSIM lower. With3-view refinement candidate28.598 vs native10-view29.153dB; expected depth improves but raw depth worsens. Do not claim overall superiority.
- [x] Equal-start10-view refinement:29.732dB; same selected views with isotropy1:29.872dB. Native29.153dB. RGB/expected depth improve, SSIM/raw depth still worse. Record30000 RGB-D/29572 flow renders,126 cold-cache RAFT calls,428/436s and1286MiB peak. No claim of complete online/full-sequence acceptance.
- [x] Full suite/activation131 pass, fresh review, evidence report. Workspace source lock/bundle updated with final implementation/evidence commits. Longer sequences/multiple seeds/live deadlines remain pending.

## Decisions

- Current short-sequence global PSNR can hide the fast balloon. Frame96 wrong position is retained as a targeted failure case.
- Background persistence is a rendering-contract correction, not an accepted quality trick. Evaluate both depth conventions and coverage.
- Independent source baselines and backend ablations have different claims. First-frame GT world gauge in original Flow4D is retained for source fidelity; SE(3) evaluation removes that gauge.
- No new learned correspondence model or surface renderer before the temporal-observation diagnosis.
- Ruling: mapping-only depth rectification must be independent of frontend prior. Optional override/test added; joint pilot loses .14dB, so no default promotion.
- Ruling: online auxiliary DSSIM reuses renders but worsens depth/memory; keep experimental, not in the selected dense schedule.
- Ruling: the successful observation diagnosis permits an offline preparation/replay helper; source final U is warped as an approximation and no online scheduling is inferred.
- Ruling: source Flow4D constructor defaults200 mapping steps but its CLI defaults50; successful baseline uses50. Failed200-step export is not the baseline.
- Ruling: source native10-view refinement and current3-view refinement have different work. Compare both stages explicitly and add10-view fixed-start forks before a final quality claim.
