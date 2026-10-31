# Source baseline for the 2026-10-30 appearance suite

Captured on 2026-10-31 before integrating automatic final refinement.
This is a source snapshot, not a new experiment or an accuracy claim.

## Development source

Continue from `work/suite-baseline-20261030` in the existing linked worktree
`DROID-W/C:workspacefilestmpflow-droid-fused-reliability-20261029`.
Its parent is `exp/fused-reliability-20261029` at
`9a5040f69dcc2f7da866d777f8724ca4ff884e8c`, plus the previously uncommitted
runtime, configuration and test changes captured here. The original branch
reference and the separate dirty `feature/u2d-flow4d` checkout are preserved.
The source inventory in `execution-source-20261030.json` records the source
bytes before organization, including untracked runtime dependencies.

## Historical stage identity

The companion `execution-checkpoint-headers-20261030.json` audits 22 saved
checkpoint headers from the 11 completed rows of
`Outputs/suite_appearance_progress_20261030.json`. All 11 online checkpoints
record source commit `9a5040f`; ten refined checkpoints record `9a5040f`, while
the `synchronous` retry refinement records `28b9777`. A commit identifier
alone does not identify the dirty source used by a historical run.

All 22 headers explicitly select GMM. Early optional Fourier code is present
in the source tree, but these runs did not select it. The faithful Fourier
implementation at `7c16004` belongs to a separate experiment and is not an
ancestor of this source baseline.

The saved reference-mapper hashes also distinguish two revisions within the
`9a5040f` execution lineage:

| Scene | Online mapper hash prefix | Refined mapper hash prefix | Refined commit |
| --- | --- | --- | --- |
| balloon2 | da4792189dc9 | da4792189dc9 | 9a5040f |
| person_tracking | da4792189dc9 | da4792189dc9 | 9a5040f |
| person_tracking2 | da4792189dc9 | da4792189dc9 | 9a5040f |
| placing_box | da4792189dc9 | da4792189dc9 | 9a5040f |
| placing_box2 | da4792189dc9 | da4792189dc9 | 9a5040f |
| placing_box3 | 59795cf59f3c | 59795cf59f3c | 9a5040f |
| sitting_rpy | da4792189dc9 | 59795cf59f3c | 9a5040f |
| sitting_static | 59795cf59f3c | 59795cf59f3c | 9a5040f |
| synchronous | da4792189dc9 | 1a98e2a045b2 | 28b9777 |
| synchronous2 | 59795cf59f3c | 59795cf59f3c | 9a5040f |
| walking_static | da4792189dc9 | da4792189dc9 | 9a5040f |

The captured worktree has mapper hash `59795cf59f3c`, including the later
empty/single-flow handling. It cannot reproduce all historical source
variants byte for byte. Header inspection did not execute pickle objects or
load tensor storage. Whole checkpoint digests in the audit are historical
recorded digests, not newly recomputed digests.

Some resume manifests record the main checkout's Git HEAD while their stage
`cwd` names this linked worktree. Such a HEAD is not authoritative for the
executed source. Use the actual stage directory and source hashes. Historical
manifests and metric files remain unchanged.

## Configuration and tool inventory

The 14 `configs/flow_droid/suite_full/resolved/*.yaml` files capture the actual
suite online settings: fast mode, hybrid depth, 1050/50 mapping updates,
stride-two delayed observations, online isotropy 1 and inline refinement 0.
The historical external refinement used 4500 iterations, isotropy 0 and all
saved training nodes. `suite_full/base.yaml` originally described a different
inline profile; it must not be treated as the historical resolved settings.

The canonical implementations are `run.py`,
`src/flow_droid/mapping/flow4d_mapper.py` and its shared backend.
`scripts/refine_flow4d.py` remains a tool for controlled forks of saved maps;
automatic final refinement is integrated in a subsequent change. The
`evaluate_full_sequence.py` evaluator accepts arbitrary valid sequence lengths.

Historical queue/watch scripts contain old process IDs or output paths.
`evaluate_fused_paper.py` and `evaluate_fused_regions.py` depend on an old
external `/tmp` paper helper. These scripts are retained as historical
evidence, not as the normal application entry point. Outputs, datasets,
pretrained weights, databases and generated paper assets are excluded from Git.

## CPU baseline before integration

With CUDA hidden, the dedicated `flow-droid` Python ran
`python -B -m unittest discover -s tests -v`: 197 tests, 158 passes,
38 skips and one failure in `test_common_union_and_frame_count`.
The old test expects a 438-frame sequence to be rejected; the evaluator
correctly accepts general sequence lengths. This known stale expectation is
preserved in this source snapshot and corrected separately. No GPU experiment
was started during source organization.
