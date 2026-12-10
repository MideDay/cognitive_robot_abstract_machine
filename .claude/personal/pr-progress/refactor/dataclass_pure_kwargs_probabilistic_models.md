### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models` from cram2 main `ee7e7f3e29`; ask before every commit
   and push; the user opens the draft PR with `api-break`, then record the PR number in the plan.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- All commits pushed to `work` at `d270b5fc3c`; `krrood check --since origin/main` is clean; tests match the
  baseline. Main's #1177 (coraplex, semDT) does not overlap; trial merge clean, not merged.

### Next
- The user opens the draft PR (body in `pr_body.md` in the `.files` folder, labels `api-break`, `maintenance`);
  then record the PR number in the plan.
