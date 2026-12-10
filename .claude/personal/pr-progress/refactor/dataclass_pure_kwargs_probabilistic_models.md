### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models` from cram2 main `ee7e7f3e29`; ask before every commit
   and push; the user opens the draft PR with `api-break`, then record the PR number in the plan.
3. Verify: positional checkers, mypy base against branch, tests in capped batches against a baseline.

### Done
- Codemods retargeted in `~/.claude/plans/keyword-only-probabilistic-models.files/`.
- Baseline checkers: 234 dataclasses and 728 methods in the source, 7 and 130 in its tests, 11 downstream
  dataclasses in experiments. Dry runs of both codemods done.

### Next
- Baseline test run with positional-call recording (`runs/base/progress.txt`), then apply the codemods.
- No bootstrap commit was made: nothing is committed or pushed yet.
