### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Pushed to `work` at `d270b5fc3c`; draft cram2 #1182 opened, number recorded in the plan.

### Next
- Merge main (1474fe53d0): conflicts in 7 `experiments` and test files from #1176; rerun the catch-up codemods and
  checks over #1176 and #1179's callers; ask before committing and pushing.
- The user sets the labels `api-break`, `maintenance` and discusses the break with tomsch420 before review.
