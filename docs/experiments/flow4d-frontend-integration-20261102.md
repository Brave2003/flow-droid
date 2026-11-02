# Flow4D frontend integration assessment — 2026-11-02

Status: source-backed proposal, not implemented or GPU-tested. The accepted
starting point is the completed `bootstrap_ba_weights` combination. The user
asked whether Flow4D's frontend optimization can be combined with it.

## What the actual reference does

Read-only reference: `/home/zhaoyong/code/Flow-Droid/Flow4DGS-SLAM`, clean commit
`ecb4e94c4a3dc3b06430bfb73c528393b3403178`. The paper's sections 3.1 and 3.3
describe camera-motion decomposition and static-map RGB-D tracking:
https://arxiv.org/html/2604.22339v2.

| Mechanism | Local reference source | Difference from accepted configuration |
| --- | --- | --- |
| Robust optical-flow ego-motion and dynamic residual mask | `utils/slam_frontend.py:345-405` | Our RAFT + measured RGB-D geometry already supplies reliable BA conflict weights, but uses a different rigid 3D fit. Importing another mask alone is not a wholly new method. |
| Flow-based initialization for each new frame | `utils/slam_frontend.py:382-446` | Our bootstrap changes only the initial chain before the first BA. There is no corresponding persistent per-frame flow initializer in the selected arm. |
| Static-map differentiable RGB-D camera tracking | `utils/slam_frontend.py:477-522`, `utils/slam_utils.py:57-61,108-145` | Reference renders only `~dygs`, then steps pose and exposure. Gaussian optimizers are cleared, not stepped during tracking. Our selected arm does not render the Gaussian map to optimize frontend source poses. |
| Mapping-camera feedback | `utils/slam_backend.py:1442-1468`, `utils/slam_frontend.py:638-645` | Flow4D sends both a map snapshot and optimized keyframe poses back to its frontend. Our source-to-mapper path is one-way. Replacing that ownership is an architectural change. |

The reference RGB-D loss uses sensor depth (the name `gt_depth` does not mean
ground-truth camera pose), motion masking, opacity weighting and an opacity
threshold for depth. The native renderer accepts camera increments. Reference
`update_pose` applies a left SE3 increment to W2C. A port must respect our
transform convention rather than copy a matrix product by its appearance.

The checked-in `configs/rgbd/bonn/config.yaml` lists 200 tracking iterations,
but the scene YAML inherits a `base_config.yaml` missing from this local
checkout. Those values are not evidence of the effective configuration of
historical Flow4D runs. No historical run is reclassified by this source read.

## A concrete issue to correct if porting

At `utils/slam_frontend.py:430-443`, `s_t = limit / (norm + 1e-10)` is used
directly for translation, whereas only the rotation's shared scale is capped
at one. Thus a nonzero translation smaller than the limit is enlarged almost
to the limit. For example, a 0.001 m translation with a 0.010 m bound becomes
approximately 0.010 m. A true upper bound would retain the 0.001 m step.

This algebra was checked on CPU for below-bound and above-bound inputs. It is
a local code finding, not proof of the cause of our Sync error, and not a
validated Flow4D accuracy fix. The read-only reference was not changed.

## Recommended integration order

1. Keep the accepted combination as the control. Add a separate per-frame
   flow-based initialization arm before the existing local pose solve. Use
   measured-depth validity, bidirectional consistency, static support and
   spatial coverage; unknown/degenerate support retains the DROID candidate.
   Preserve small motions with genuine upper bounds. Reuse cached compatible
   flow evidence where available. This extends one-time initialization; it
   must be measured after BA, which can overwrite an initializer's gain.
2. Separately test static-map RGB-D pose refinement starting from the accepted
   DROID pose. Use an immutable map containing only already-processed frames,
   freeze Gaussian geometry/motion/opacity, and refine only the current camera
   and, if needed, tracking exposure. Record map version, support, update size,
   loss before/after and additional time. Compare on fixed reliable support
   and reject unreliable updates. Retain DROID `source` and separate `refined`
   outputs. Initially this is a second localization output and mapper input;
   it does not revise the DROID graph or claim a source-trajectory gain.
3. Only if these independent arms help, combine them. Persistent RGB-D
   relative factors inside local BA are a further alternative if initializer
   improvements are undone by BA. Do not add them in the same first experiment
   or treat same-flow weights and factors as independent measurements.

Full Flow4D-style feedback to DROID would also require a consistent policy
for keyframe poses, inverse depth, affine variables, uncertainty, graph
references and mapper gauge. It is outside the current one-way architecture;
there is no silent pose overwrite or frontend replacement in this selection.

## Existing negative evidence and acceptance

The old `prebirth_pose_iterations:15` already tested static-map camera fitting
at incoming mapper nodes and worsened full Sync2 results. The three-camera
geometry window also worsened same-node ATE in all three scenes. These remain
negative evidence. Running all-frame causal tracking is a different scope,
not evidence that the same objective will suddenly work. A map learned from
incorrect poses can reinforce those poses; lower render loss alone is not
localization improvement. The accepted configuration keeps these switches off.

Use full Sync332, Sync2358 and Box2677, seed43 and the same automatic final4500.
Report original online source and any new refined trajectory separately on
the same tracked-frame intersection, with rigid SE3 scale1 ATE, true1s RPE,
coverage/fallback counts and latency. Separately report full offline-filled
source metrics. Assess reconstruction with corresponding cameras and the
same common nontraining frame IDs. Add seeds only after full-sequence evidence
supports a candidate. Do not use final maps, future frames or GT for tracking.

This assessment launches no new training and does not reopen novel-view
ghost, Gaussian deletion, opacity or deformation work.
