# Mask-source Study Implementation Plan

**Goal:** Run U + Motion Support, YOLO, and No mask in the same Flow-Droid mapper on the authorized RTX 5090 GPUs 0–3, without touching other jobs.

**Architecture:** Reuse stored-camera mapping replay and the existing Gaussian backend. Prepare one immutable observation/pose/uncertainty archive and one cached YOLO mask set per scene. Run fresh maps with identical cameras, observations, seed and optimization schedule; only allocation policy varies.

**Spec:** `/home/brave/flow-droid-local/review_artifacts/mapping_contributions_revision/mask_source_experiment_plan.md`; user subsequently authorized direct execution on GPUs 0–3.

## Constraints
- Three arms only: `u_support`, `yolo`, `none`. No mask means static-only allocation over valid inputs.
- Existing default behavior remains unchanged when no experiment policy is specified.
- Preserve current flow-validity sanitization in all arms; do not inadvertently vary it with the temporal-support switch.
- Fresh maps, fixed camera poses and mapping observation IDs; no relabeling checkpoints or old results.
- Initial sample: full Bonn synchronous2, person_tracking2, balloon. Seed 43; init/per-node/final iterations 1050/50/4500, final isotropy 0. Short smokes separately recorded.
- No unrelated process termination, source overwrite, commits or pushes. Code lives on `work/mask-source-study-20261105` and a new remote snapshot.
- Read-only source datasets/weights. Download needed assets directly on the server through its proxy.

## Task 1: Backend and replay policy (integration owner)
- Add optional `mask_source` and `mask_cache` options and replay CLI controls.
- `u_support` retains native U/nonrigid/temporal evidence behavior; YOLO uses saved boolean dynamic masks; none supplies empty dynamic/all-static masks.
- Define cached masks as per-frame compressed NPZ files `<frame_id>.npz` containing boolean `dynamic` of image height/width; directory manifest binds frame IDs, model/config and input provenance.
- Separate common flow sanitization from evidence policy. Preserve masks through birth, loss, checkpoint and evaluator loading.
- Test malformed/missing masks, all-static behavior and native policy preservation; exercise real GPU paths.

## Task 2: Shared input and YOLO cache preparation
- Reuse `prepare_mapping_observations.py`/`replay_flow4d.py` conventions; derive a shared archive from one source run's actual saved mapping-node IDs, source poses and U. Preserve unknown U when warping.
- Generate YOLOv9e-seg masks on the same reader images, explicit weights/confidence/class selection, nearest resize and provenance hashes. Empty detections produce an empty dynamic mask, never synthetic people or manual completion.
- No model download during inference; weights passed explicitly.

## Task 3: Queue and common-input evaluation
- Schedule scene preparation followed by three independent arm jobs on authorized cards with measured free-memory admission. One study job per card; never kill other users' jobs.
- Persist commands, source/config/input hashes, per-phase states, logs, exit status, runtimes and peak memory. No silent retries.
- Evaluate fresh maps at shared source cameras on identical all-frame and non-training inputs. Publish measured PSNR/SSIM/LPIPS and equal-scene means only after successful completion.

## Review focus
- No mask must not disable all supervision or create dynamic primitives.
- Unknown U and missing depth must not become spurious dynamic candidates.
- The YOLO policy must survive camera refresh/checkpoint reload.
- All arms must share flow-validity handling and cameras.
- Asynchronous queue completion must mean refinement and evaluation finished, not merely tracking ended.
