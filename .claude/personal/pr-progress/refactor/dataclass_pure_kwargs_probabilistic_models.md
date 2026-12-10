### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models` from cram2 main `ee7e7f3e29`; ask before every commit
   and push; the user opens the draft PR with `api-break`, then record the PR number in the plan.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Local commits: dataclasses, method parameters, merge of main (#1172), its call sites, then check fixes for
  type hints, docstrings and nesting (one commit each). Nothing pushed.

### Next
- Waiting for the user's approval of new names for the 21 preposition-named methods; commit them on their own.
- Then run all test batches again, and ask before pushing to `work`.
- Codemods and run logs: `~/.claude/plans/keyword-only-probabilistic-models.files/`.
