### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models` from cram2 main `ee7e7f3e29`; ask before every commit
   and push; the user opens the draft PR with `api-break`, then record the PR number in the plan.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Commit 1 `5499fe0fdd` (local only), tests match the baseline.
- Commit 2 changes in the working tree: code, call sites and docs; no positional definitions left in the package.
- First test pass found three wrong call sites (StepMix.fit, Layer.marginal, the grounding callback); fixed.
- semDT users and experiments match the baseline; doc failures left are broken on main already.

### Next
- Rerun of learning, krrood_eql and krrood_features is running (`runs/methods_fixed/`).
- Ask before committing commit 2, then commit 3, then ask before pushing to `work`.
- Codemods and run logs: `~/.claude/plans/keyword-only-probabilistic-models.files/`.
