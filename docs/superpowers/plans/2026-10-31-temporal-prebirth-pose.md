# Fourier K4 and prebirth pose experiment

Execution worktree: `C:workspacefilestmpflow-droid-fused-reliability-20261029`,
branch `work/suite-baseline-20261030`, based on the recovered Oct30 runtime.

1. Port the local efficient-4DGS-SLAM@70940c1 opacity and SO(3) rotation Fourier
   profile: K4, bias2, source learning rates and regularizers. Preserve old GMM
   loading for fresh matched controls and historical inspection.
2. Before registering a new node or inserting points, freeze the existing map
   and locate only the new camera using static RGB-D support. Keep the first
   node anchored and source poses independent. Default disabled; experimental
   budget 15, no map-to-tracker feedback or joint pose-window changes.
3. Preserve screen-radius history through clone/split until pruning consumes
   it. Verify true topology and Adam alignment on CPU.
4. Seal a single clean source commit. Two 160-frame CUDA smokes must complete
   automatic final_refine20; camera translation AND rotation gradients must
   be nonzero with a supported improving pose update, and RGB-D rendering must
   produce finite nonzero Fourier opacity AND rotation gradients.
5. Run Sync2 full358, seed43, online1050/50, automatic final4500/iso0 for
   GMM/Fourier × prebirth0/15. GPU2/3 each at most two jobs, memory permitting.
   Never overwrite prior runs or mix old external refinement runtime.
6. Evaluate every frame with own source cameras and common GMM0 source cameras;
   report common nontraining frames separately. Compare full source trajectory
   and saved-node active trajectory as distinct quantities. Render the same
   Fig1 novel camera/time for all models; do not infer ghost removal from PSNR.

Acceptance: passing CPU regressions, verified native mechanisms, all final
manifests/trajectories/config/source provenance, measured quality/localization/
work/memory, and explicit negative results or unresolved limitations. Per-point
observation lifecycle/association, coverage loss and relative pose prior remain
separate mechanisms and are not silently bundled into this matrix.
