# Automatic final refinement implementation plan

> **For agentic workers:** Use `superpowers:executing-plans` for implementation;
> existing subagents independently review source and the final diff.

**Goal:** A single `run.py` performs online mapping and automatic final refinement.

**Architecture:** Reuse the actual suite baseline `7f7572f` and existing mapper
and backend. Consolidate refinement in `SLAM.terminate()` and retain the
existing backend optimizer and all saved nodes.

**Tech Stack:** Python, PyTorch, unittest; native CUDA checks remain pending.

**Spec:** `docs/superpowers/specs/2026-10-31-automatic-final-refine-design.md`.

## Global constraints

- GPU execution remains on hold; all checks in this task hide CUDA.
- Preserve frontend uncertainty/affine/DINO/local BA and disable loop/global BA.
- Do not rewrite historical outputs or replace online settings with final settings.
- Preserve accumulated-depth, GMM, node selection, topology and Adam state.

## Review focus

- Pending nodes must reach the before checkpoint before any final optimization.
- A positive budget runs once; zero skips; failure cannot write a success manifest.
- Fast mode cannot turn the configured 4500 steps into 3000.
- Final isotropy/RNG must be applied only after the online-before snapshot.
- All saved nodes remain eligible and defer alone cannot resynchronize cameras.

## Task 1: stage integration and regression coverage

- [x] Freeze the actual prior source and record its known CPU test failure.
- [x] Add CPU behavior tests in `tests/test_flow4d_final_refine.py` covering
  termination dispatch, stage order, phase settings, all-node sampling,
  idempotence, zero/failure and invalid options. Observe failures first.
- [x] Consolidate `flow4d_mapper.py` and `slam.py`; validate final options in
  `u2d_runtime.py`; preserve the budget in `run.py`.
- [x] Update canonical `suite_full` configs to the shared 4500/iso0 stage;
  retain the exact previous settings in the source snapshot and inventory.
- [x] Correct only the stale 439-frame assertion in `test_fused_reliability.py`.
- [x] Run focused checks and the full CPU unittest suite. Record CUDA skips.
- [x] Review the complete diff independently, write `README_EXECUTION.md`,
  update workspace state, and commit the integrated code locally.
