# Backend non-rigid evidence mask: 140-frame pre screen

Status: **failed the preregistered expected-depth non-inferiority check**;
independently reviewed. The isolated runtime and all evidence remain available.
The candidate is not integrated into main and will not be refined, expanded to
439 frames or rescued by extra optimization under this experiment.

The proposed backend-only mask combined the frontend's unchanged U-static mask
with non-rigid evidence from already cached bidirectional flow, measured depth
in both views, and the available mapping poses. Only supported U-static pixels
could become dynamic; missing correspondence fell back to U. The combined mask
was used by birth and existing backend supervision, and was saved with the
checkpoint. No frontend U/BA change, new network, map-to-tracker feedback, or
old-Gaussian relabeling was introduced. `reliable_rigid` in the evidence log
means only that available evidence did not exceed the chosen non-rigidity
threshold; it does not establish semantic ground-truth motion or full
occlusion detection.

Fresh live control and candidate used the **same** U-branch runtime commit
`67b000dc`, seed and sampling seed 43, GMM, 140 inputs, 3/1 view/history,
stride 3, 1,050 initial and 50 per subsequent node, and Flow4D
`refine_iterations=0`. The only planned mechanism difference was evidence off
versus on. The actual configs also show `run.py` fast mode changed the shared,
unrelated `mapping.final_refine_iters` from 20,000 to 3,000 in both arms;
Flow4D refinement remained zero and neither checkpoint was refined. Both
runs completed: 63 actual nodes (18 keyframes) and 4,150 updates each, with
legal causal observation anchors. Their actual training IDs and native's 28
training IDs leave the same 60-frame complement. All systems use their own
estimated camera trajectory and the same 512×384 rectified-depth evaluator;
per-frame valid-depth counts and float LPIPS weights match. The native
reference's seven prior metrics, including float LPIPS, match the new render
bit-for-bit on all 60 frames.

| Pre stage | Full PSNR dB | Full SSIM | Raw depth L1 m | Expected depth L1 m | Mean opacity | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 25.696664 | 0.899168 | 0.046697 | 0.052743 | 0.995533 | 0.158214 |
| U evidence off | 26.586777 | 0.905138 | 0.039939 | 0.044719 | 0.996900 | 0.153420 |
| U evidence on | 26.798267 | 0.906257 | 0.040532 | 0.048844 | 0.995226 | 0.146771 |

The thresholded coverage fraction is identical across all three. Relative to
off, on improved mean PSNR by 0.211489 dB, SSIM by 0.001119 and LPIPS by
−0.006649, but increased raw-depth error by 0.592261 mm and expected-depth
error by 4.124353 mm. The frozen allowed expected-depth increase was
`max(1 mm, 2% of control)` = 1 mm, so the pre safety screen fails even though
the appearance-improvement condition is met. Expected-depth error worsened on
56/60 frames and improved on 4; its median increase was 4.565 mm. Raw depth
worsened on 39/60, mean opacity decreased on all 60, while the ≥0.5 coverage
fraction was unchanged on all 60. PSNR improved on 42/60, SSIM on 37/60 and
LPIPS on 48/60. These correlations do not establish the cause of the geometry
regression.

There were 62 birth and 47 revision evidence events; all used cached flow and
recorded zero added RAFT calls. On events, the fraction of image-pixel records
marked for U-static promotion was 1.243895% for birth and 1.302776% for
revision. Event pixels overlap across revisions and are neither unique
samples, a number of born Gaussians, nor a motion accuracy estimate. Total
instrumented evidence time was 0.482 s and additional cached-flow uploads
342,884,352 bytes. This does not include every possible system overhead.

Control/candidate final static Gaussian counts were 20,369/18,376 and dynamic
counts 7,434/7,732. Both initially sampled 5,229 points; after initial
optimization their static/dynamic counts were 13,210/3,279 and 13,214/3,280,
so separate runs were not bitwise identical even before evidence could act.
Final offset storage was 5,620,104/5,845,392 bytes. Candidate evidence-mask
storage at the last node was 24,772,608 bytes; its temporal-parameter storage
was 804,128 bytes at the last node and 806,520 bytes maximum over mapping
rows. Maximum reported Torch mapping allocation was 498,688,000/508,343,296
bytes. The recorder's last-node values and maxima are distinguished in the
summary.

Full-trajectory rigid SE(3), no-scale-fit ATE RMSE was 0.017200/0.017199 m
and translation RPE RMSE 0.012238/0.012238 m for off/on; causal per-frame ATE
was not retained. Control/candidate mapping-row host sums were 205.85/205.77 s
and guard wall times 256.40/258.80 s. The GPU pairs and external contention
differed, so these are descriptive and not a speedup claim. Both arms recorded
124 backend flow-network calls plus 45 separate source-derived delayed
observation warps; the evidence path added no calls. Both recorded 17,799 RGBD
renders, with 11,526/11,444 flow renders.

The runtime branch is `impl/u-birth-evidence-20261028` at `67b000dc`; the
float evaluator is `eval/u-evidence-lpips-20261028` at `8bf223e`. CPU tests
ran 166 with 130 passed and 36 GPU skips; the full GPU suite ran 166/166 with
no skips. The preregistered protocol, actual-config audit, checkpoints, source
hashes, guards, observations, per-frame metrics and evidence event logs are
under `Outputs/nonrigid_u_evidence_20261028/`. This 140-frame single-seed
screen does not supersede the independently reviewed corrected-GMM 439-frame
results or the separate 640×480 paper-metric assessment.
