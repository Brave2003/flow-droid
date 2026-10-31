# Automatic Flow4D final refinement

The user requires one complete implementation based on the actual October 30
suite source, with final refinement automatically following online mapping.
The immutable source snapshot is `7f7572f`; new development stays on
`work/suite-baseline-20261030`. GPU execution is on hold.

Use `SLAM.terminate() -> Flow4DMapper.final_refine()` as the single stage
boundary. The mapper first drains pending keyframes and supported additional
observations, then saves and evaluates `before_refine.pt`. Termination calls
final refinement on that same mapper, backend, Gaussian parameters, offsets
and Adam state. Success saves the final map, after metrics and a stage
manifest. Zero iterations skip refinement, and a completed stage cannot run
twice. Exceptions propagate through the existing child-failure handling.

The Flow4D budget remains `mapping.flow4d.refine_iterations`; it is the single
authority for this backend. The generic `mapping.final_refine_iters` belongs
to the upstream mapper and must not override it. Fast mode cannot alter the
Flow4D budget. The application uses existing `run.py`; no second source copy,
external refinement process or frozen frontend prefix is introduced.

The canonical suite configs use online 1050/50 updates, isotropy 1, then final
4500 updates, `refine_isotropic_weight: 0`, stage seed 43 (defaulting to
the run's `setup_seed`, with an optional `refine_seed` override) and
`refine_view_limit: 0`. Zero view limit means draw up to ten distinct views
per step from all saved nodes, including additional observations. Preserve
view insertion order, flow settings, accumulated-depth loss, fixed cameras,
fixed topology and exposure policy. Reset global stage RNGs at the boundary;
preserve the Gaussian independent sampling generator and Adam state. Source
poses are synchronized only if final frontend BA actually ran; defer alone
must not change cameras. Loop/global BA and feedback remain disabled in the
canonical configs.

The existing direct-at-online-end path and an external worker were considered.
The termination path is selected because it has an explicit `final_refine`
hook and can order optional frontend finalization without duplicate work.
Historical fork scripts remain available for explicit ablations. Legacy
configs without phase-specific isotropy retain their existing isotropy.

Record the original online options and effective final options, seed, actual
training IDs, source commit and source hashes in `final_refine_manifest.json`.
The existing checkpoint and metrics are retained. Backend evaluations cover
saved training nodes; full-frame evaluation remains the same repository's
`evaluate_full_sequence.py`, after source trajectory filling. This change
does not claim new accuracy, exact historical numerical equality, or a fix
for Fig. 1's dynamic-Gaussian artifact.
