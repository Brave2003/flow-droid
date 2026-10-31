# Full-image PSNR reconciliation and diagnosis — 2026-10-29

The user's requested primary quantity is **full-image** PSNR. Under the same native 640×480 RGB-undistorted/raw-depth reader and each saved map's own estimated camera trajectory, none of these retained post-refinement maps reaches 30 dB full-image PSNR. The historical original Flow4D value 30.071 dB is the released evaluator's **RGB-D-masked** PSNR, not a full-image result. The historical native map's actual full-image post result is 26.477 dB. These are retained-export evaluations; they do not exclude a different original run or camera state attaining a different full-image number.

## Full-image primary comparison

All rows are arithmetic means of per-frame metrics over all 439 inputs, including training views. RGB is clamped float. Post raw and exposure-observed RGB coincide. SSIM and cached AlexNet LPIPS use the full image; LPIPS is lower-is-better. Depth is expected rendered depth against the same raw-depth reader, in millimeters.

| System | 640×480 post full PSNR dB | SSIM | LPIPS | Expected depth mm | 512×384 post full PSNR dB |
|---|---:|---:|---:|---:|---:|
| Original Flow4D retained native | 26.4771 | .89594 | .19497 | 68.371 | 26.7252 |
| Historical corrected GMM | 27.6193 | .90460 | .17827 | 44.229 | 28.0649 |
| Historical faithful Fourier | 27.7489 | .90674 | .17235 | 41.195 | 28.1950 |
| New hybrid base | 27.5834 | .90518 | .17872 | 40.323 | 28.0252 |
| New base + U | 27.8004 | .90741 | .17299 | 42.083 | 28.2647 |
| New base + scheduler | 27.5247 | .90522 | .17818 | 43.552 | 27.9552 |
| New base + U + scheduler | 27.7744 | .90632 | .17383 | 41.999 | 28.2564 |

The 512 column is a separate full-image protocol with resized RGB and rectified depth, not the 640 metric. The effective fresh configuration sets both crop edges to zero. The 640 native export trails the new base/U/scheduler/both by 1.1063/1.3233/1.0476/1.2974 dB, respectively. Relative to historical GMM, the new base and scheduler are lower by 0.0360 and 0.0946 dB; U and both are higher by 0.1811 and 0.1551 dB. These are real observations under this evaluation, not controlled isolated effects: training, number of nodes, cameras, objective work and concurrency differ.

On the freshly recomputed intersection excluding the union of native, historical GMM/Fourier and all four fresh training sets, 203 frames remain. Full-image 640 post PSNR is native 26.0866, GMM 26.8968, Fourier 26.9491, base 26.8514, U 27.0060, scheduler 26.7507 and both 26.8973 dB. The count happens to equal the historical 203 but was recomputed from the actual union. Each fresh arm alone has 170 training and 269 nontraining frames: post training/nontraining PSNR is base 28.6859/26.8866, U 28.9892/27.0491, scheduler 28.6855/26.7911 and both 29.0602/26.9619. Native has 89 training frames at 27.9470 and 350 other frames at 26.1033; historical GMM has 186 at 28.6389 and 253 at 26.8697. These per-system partitions are not matched sets.

For the released-code frame range 0–437 only, full-image post PSNR is native 26.4732, GMM 27.6215, Fourier 27.7487, base 27.5840, U 27.7999, scheduler 27.5236 and both 27.7769 dB. The 439-frame values above remain primary.

## The substantial pre-stage loss is real

The same 640×480 observed full-image pre PSNR / expected-depth error is historical GMM 26.0643 dB / 45.545 mm, versus new base 23.2944 dB / 61.677 mm: −2.7699 dB and +16.132 mm. On the independently evaluated 512×384 full-image protocol it is 26.3525→23.4120 dB and 45.248→61.453 mm. Thus a large pre-stage regression survives the protocol change and warrants investigation. New U, scheduler and both pre full-image 640 results are 24.3769, 24.3664 and 24.2885 dB, respectively; all remain below historical GMM. Pre-stage full-image observed values use exposure correction; the original-code masked PSNR uses raw image, so their differences cannot be decomposed as if they came from the same image.

## What the original code counts

The retained original source [eval_utils.py](/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM/utils/eval_utils.py:507) builds the RGB-positive channel mask, intersects it with depth > 0 at lines 509–510, and computes PSNR on the selected RGB values at line 514. SSIM and LPIPS are full-image. For the same all439 post images, masked PSNR is native 30.0710, GMM 31.2765, Fourier 31.7061, base 31.1925, U 31.6294, scheduler 31.1740 and both 31.3345 dB. These are supplemental and do not satisfy the full-image target.

Across all frames, 14.461% of RGB channels are excluded by that mask. Using exact per-frame PSNR and channel counts, the excluded channels contribute 55.32% of native total squared RGB error, 58.48% of GMM, 60.28% of Fourier, 58.39% of base, 59.29% of U, 58.43% of scheduler and 57.49% of both. These are pooled sums over 439 images, not mean PSNR differences or a causal attribution. The calculation applies to post raw/observed images only.

The all439 native/base/U post maps were independently rerendered for a spatial
partition; their full-image per-frame PSNR agrees with the retained evaluation
within 0.000004 dB. A unit image passed through the exact native bilinear remap
identifies pixels without full input support, including partially supported
edge pixels. The first four rows below are disjoint pixel regions; the last
two are a separate overlapping border split. Percentages are pooled pixel
counts and pooled full-image squared RGB error, not mean-frame PSNR.

| Region | Pixels | Native SSE | Base SSE | U SSE |
|---|---:|---:|---:|---:|
| Remap lacks full input support | .593% | 45.646% | 47.868% | 48.794% |
| Full-support all-black RGB | .179% | .060% | .088% | .083% |
| Full-support nonblack RGB, raw depth invalid | 13.271% | 9.310% | 10.088% | 10.066% |
| Full-support nonblack RGB, raw depth valid | 85.956% | 44.984% | 41.957% | 41.056% |
| Outer 10-pixel border | 7.161% | 49.629% | 52.174% | 53.018% |
| Interior | 92.839% | 50.371% | 47.826% | 46.982% |

Among full-support nonblack pixels, 1.324% of all pixels contain at least one
zero RGB channel; their SSE share is .972% / 1.084% / 1.049% for native/base/U.
This separates zero-valued scene channels from the all-black and incomplete
remap-support categories. The undistorted RGB target includes synthetic
out-of-domain or partly supported boundaries, while the renderer uses an ideal
pinhole image. This convention localizes a large share of the measured error;
the retained renders alone do not isolate why predictions differ at the boundary,
and substantial error remains in the fully supported scene. A distortion-consistent
raw-sensor-RGB evaluation could be a separate future protocol, not a replacement
for these full-image scores.

Three predetermined spatial probes are retained at [frame 96](/home/zhaoyong/code/Flow-Droid/DROID-W/Outputs/fused_reliability_20261029/paper_protocol/diagnostic/frame-096.png), [frame 220](/home/zhaoyong/code/Flow-Droid/DROID-W/Outputs/fused_reliability_20261029/paper_protocol/diagnostic/frame-220.png), and [frame 350](/home/zhaoyong/code/Flow-Droid/DROID-W/Outputs/fused_reliability_20261029/paper_protocol/diagnostic/frame-350.png). A 10-pixel outer band covers 7.16% of pixels but contributes 40.5–72.1% of base and 48.0–72.5% of U squared RGB error across those three probes. This is a small selected diagnostic, not an all-sequence border estimate. The native panel uses its retained quantized 8-bit render, while fresh images are float before display, and cameras differ. The visible border and object/edge errors motivate further analysis; they do not identify whether geometry, calibration, visibility or pose is the cause.

RGB is not globally deprived of supervision where depth is missing: [mapping_loss.py](/home/zhaoyong/code/Flow-Droid/DROID-W/C:workspacefilestmpflow-droid-fused-reliability-20261029/src/flow_droid/mapping/reference/mapping_loss.py:39) and the native mapping loss construct separate RGB-boundary and depth-valid masks. Measured depth is still required for birth, and black-boundary masking exists; their contribution to the residual is unproven. The native source passes frontend cameras to original rendering ([slam.py](/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM/slam.py:242)) and syncs backend keyframe poses into frontend cameras ([slam_frontend.py](/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM/utils/slam_frontend.py:639)). The retained native backend optimized camera/exposure state was not independently archived. Whether evaluating the retained exported frontend cameras accounts for any discrepancy is therefore unmeasured; no GT pose fitting was used.

## Configuration and work audit

| Dimension | Historical corrected GMM | New common base |
|---|---|---|
| Tracking depth prior | corrected focal Metric3D learned | locally continuous registered sensor priority with corrected Metric3D fallback; missing if neither valid |
| Temporal observations | 53 keyframes + 133 delayed; 186 nodes | 53 + 117; 170 nodes |
| Mapping updates | 10,300 | 9,500 |
| Flow | dense bidirectional | sparse flow, dense every 4; different actual render counts |
| Isotropy weight | 10 | 1 |
| Other common settings | seed/sampling 43, stride 3, 3/1 window/history, 1,050 + 50 steps, GMM, local BA, no loop/global BA or map feedback | same declared settings |
| Refinement | own-map fixed fork, 1,500 steps; view limit 0 samples up to 10 | own-map inline, 1,500 steps; view limit 0 samples up to 10 |
| Refinement loss | RGB L1/DSSIM λ=.2, depth L1 weight .1, mask and flow terms, no exposure refinement | same broad loss family; sparse flow and different map/camera states alter actual work |

The historical refinement used 30,000 RGB-D / 29,872 flow renders; the new base used 30,000 / 7,466 plus sparse pairs. The native original performs its own tracking and mapping and is not a matched work or pose control. Different representation, camera trajectories, render scale and opacity conventions remain possible contributors to full-image error. These are hypotheses; the existing runs do not isolate them. No retraining or parameter sweep was performed.

## Validation and reproducibility

Four own TUM trajectories contain exactly IDs 0–438. Quaternion-to-matrix conversion already passed strict SE(3) validation: maximum orthogonality error ≤9.99e-16 and determinant error ≤1.56e-15. No SO(3) projection was needed; saved camera matrices and translations are byte-identical to the conversion, with source/derived SHA-256 and per-arm provenance retained. There was no optimization or GT fitting in evaluation; GT timestamps only participate in the native input association.

All eight fresh passes have 439 unique frames. Their native effective config and ordered RGB/depth input manifest hashes match the archived native/GMM/Fourier manifests, and per-frame RGB-D valid-channel counts match across every historical and new pass. Calibration is 640×480, fx=542.822841, fy=542.57687, cx=315.59352, cy=237.756098, depth scale 5000, RGB undistorted and depth unrectified. The preserved native-reader audit established pixel equality for all 439 frames and bitwise projection equality. Per-pass manifests preserve checkpoint, camera, evaluator, reference source, weights and calibration hashes; results, logs, camera files and images are under `Outputs/fused_reliability_20261029/paper_protocol/`. The reference renderer, loss-utils and temporal reconstruction files used here have identical hashes to the validated evaluator tree.

The retained cameras were created by `scripts/prepare_fused_paper.py`. With a fresh output directory, run `bash paper_protocol/reproduce.sh FRESH_OUTPUT 3` from the output directory, or supply the script's absolute path; it uses each retained checkpoint and own camera provenance. `scripts/evaluate_fused_paper.py` loads the preserved independently validated paper module without modifying training-source files. `scripts/summarize_fused_paper.py` validates all stages, input hashes and frame masks and recomputes the actual common union; `scripts/diagnose_fused_paper.py` makes the three fixed panels. `scripts/evaluate_fused_regions.py` records the all439 spatial partition, per-frame outputs and code/checkpoint/camera hashes. The analysis archive and source hashes are in the same output directory. Training checkpoints and previous results were not changed.

