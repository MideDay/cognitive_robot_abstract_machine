### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182; main `1474fe53d0` merged and pushed at `1ff2979aac`, merge probe clean.
- `krrood check --since origin/main` clean; `experiments` tests pass at `1ff2979aac` with the root conftest and
  regenerated ORM interfaces where the folder needs them. PM and krrood tests not rerun: main changed neither.
- Answered the user's two review comments; removed a repeated `@called_positionally`, pushed at `adf13c8bf9`
  (merge probe clean, `krrood check` clean, learning tests pass).

### Next
- The user sets the labels `api-break`, `maintenance` and discusses the break with tomsch420 before review.
