### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models` from cram2 main `ee7e7f3e29`; ask before every commit
   and push; the user opens the draft PR with `api-break`, then record the PR number in the plan.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Local commits: dataclasses, method parameters, merge of main (#1172), its call sites, check fixes for type
  hints, docstrings and nesting. Nothing pushed.
- Full test run matches the baseline. Renames of the 21 flagged names left out at the user's request.

### Next
- Ask to commit the two docs rebuilt without reformatting, and to push to `work`.
- Prepare title, body and `api-break` label for the user's draft PR; record the PR number in the plan.
- Raise the renames before the PR is marked ready: CI's rule check reports them.
