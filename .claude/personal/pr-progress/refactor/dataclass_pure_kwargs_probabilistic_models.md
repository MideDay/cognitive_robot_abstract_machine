### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182 is ready for review; head `a7f68cf82f` on `work` (merge of main `9fe3bb1e82`, which brings the probabilistic dropout PR #1188).
- Merge conflicts in four loss/test files resolved by taking main's keyword-only API; positional calls of `encoded`, `convert`, `from_matrix`, `to_namespace` changed to keywords.
- Merged tree tests: learning, region graphs, tensorized (only the 11 known jax failures), other probabilistic-models directories, experiments circuit_learning all pass.
- CI on `a67544198e`: 53 passed, 3 skipped, 1 failed (coraplex `test_a_statement_grounded_again_is_tried_without_what_already_ended`; passes locally, likely timing flake, not confirmed on main).

### Next
- CI on `a7f68cf82f` (not yet run).
- Decide whether to re-run the failed coraplex job.
- LucaKro's approval predates later pushes (`REVIEW_REQUIRED`): ask for another look.
- User adds `api-break`, discusses the break with tomsch420, resolves the open thread.
