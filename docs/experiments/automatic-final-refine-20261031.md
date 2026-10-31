# Unified online mapping and automatic final refinement

## Source and behavior

The development branch is `work/suite-baseline-20261030`, based on immutable
snapshot `7f7572f` of the actual October 30 execution worktree. The snapshot
preserves all 112 inventoried Python source files and the 14 historical
resolved configs byte for byte. The subsequent integration changes the
application lifecycle and stage configuration; it does not change the
reference refinement loss, renderer, temporal model, frontend or node selection.

`run.py -> SLAM.mapping -> mapper.run -> SLAM.terminate -> mapper.final_refine`
is now the normal application path. Online completion drains the pending
nodes and saves the online-before checkpoint. Final refinement uses the same
mapper/backend, Gaussian parameters, offsets and Adam state. The only final
budget is `mapping.flow4d.refine_iterations`, independent of the upstream
mapper's generic budget and of fast mode.

The 14 canonical resolved configs and their scene aliases use online isotropy
1, final isotropy 0 and 4500 final steps. Their other online settings match
the source snapshot. The final stage resets the global RNGs to the run seed
(43 in the suite), leaves the Gaussian sampling generator intact, and retains
all saved training nodes. Each step samples up to ten distinct nodes from
the full insertion-ordered pool. Camera synchronization occurs only when
final frontend BA actually ran; suite loop/global BA and feedback remain off.

The final map and effective options are saved after optimization. Only after
the after evaluation and atomic manifest publication succeed does the mapper
mark the stage complete. A zero budget skips it. A completed call is
idempotent; a failed or already-running stage refuses another optimization
attempt. The existing `backend.refinement_completed` flag continues to mean
that optimization finished, and is not treated as proof that all stage
artifacts were published. Exceptions propagate through the existing process
failure handling.

The four old queue/generator/watcher CLI entry points now exit before their
historical main functions. They cannot automatically fork another refinement
or regenerate the new resolved configs. The old cross-worktree source fallback
was removed. `refine_flow4d.py` remains available for explicit saved-map
ablations, using this repository's backend.

## Verification on 2026-10-31

All checks used `/home/zhaoyong/miniconda3/envs/flow-droid/bin/python` with
`CUDA_VISIBLE_DEVICES=''` and `PYTHONDONTWRITEBYTECODE=1`.

| Check | Result |
| --- | --- |
| Original source snapshot suite | 197 tests: 158 passes, 38 skips, one stale frame-count assertion |
| Integrated full unittest discovery | 207 tests in 6.636 s: 169 passes, 38 skips, no failures |
| Canonical config and alias loading/preflight | All 14 pairs pass and resolve to the same effective config |
| Additional Balloon entry preflight | Pass |
| Old four CLI entry points | All exit with status 1 before historical main; config hashes unchanged |
| Integration `git diff --check` | Pass |
| Independent source/diff reviews | Two reviewers; identified duplicate-worker and premature-completion boundaries corrected |

The full test command was:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/zhaoyong/miniconda3/envs/flow-droid/bin/python -B \
  -m unittest discover -s tests -v
```

The original failure expected a 438-frame sequence to be invalid. The
general-sequence evaluator correctly accepts it; only that stale assertion
was corrected. The original failing result remains recorded in the baseline.

New lifecycle tests cover pending-node draining before the before checkpoint,
single termination dispatch, zero budgets, repeat calls, stage options/RNG,
preserved Adam state and cameras, invalid options and optimization/save/
evaluation/manifest failures. The latter three were observed failing before
the completion-state fix.

Two additional tests execute the real
`Flow4DMapper.final_refine -> Flow4DBackend.color_refinement ->
ReferenceMapping.color_refinement` path on CPU. A 17-node insertion-ordered
fixture includes additional observations and validates literal seed-43 draws
of ten without replacement over two steps, including pool rebuilding. A
four-node fixture validates the smaller-pool case. Adam starts with nonzero
moments, retains its identity and advances from step 1 to step 3. Replacing
the stage entry with the old snapshot implementation makes the sampling test
fail, confirming sensitivity to the RNG regression.

These tests replace native rasterization, image-loss inputs and persistence/
evaluation boundaries. They validate control flow and the real refinement
sampling/optimizer loop, not CUDA gradients, native image quality or exact
historical numerical equality. Cold-loader versus retained runtime/cache
differences also preclude an unmeasured equality claim for timing or memory.

## Remaining execution work

GPU startup remains on hold following the user's request to organize the code
first. Native short-sequence and full-sequence execution have not been run
for this integration; the 38 CUDA-dependent tests are unverified skips.
No accuracy gain or Fig. 1 dynamic-Gaussian artifact fix is claimed.

Future pose work must build on this unified branch. Previously prepared
camera-v2 execution packages are historical preparation artifacts and require
a source comparison/rebase before execution; they are not the active source
for one half of a new experiment. Standard backend before/after metrics cover
saved training nodes. Full-frame metrics use this branch's evaluator after
the source trajectory has been filled, with their own explicit scope.
