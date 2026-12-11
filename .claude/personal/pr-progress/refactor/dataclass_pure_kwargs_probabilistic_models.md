### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182 is ready for review; head `a7f68cf82f` on `work` (merge of main `9fe3bb1e82`, which brings probabilistic dropout PR #1188).
- Merge conflicts in four loss/test files resolved by taking main's keyword-only API; positional calls of `encoded`, `convert`, `from_matrix`, `to_namespace` changed to keywords.
- CI on `a7f68cf82f`: 54 passed, 1 skipped, none failing.
- Earlier coraplex failure (`test_a_statement_grounded_again_is_tried_without_what_already_ended`) on `a67544198e` passed locally and on the next run; likely a timing flake, not confirmed on main.

### Next
- LucaKro's approval predates later pushes (`REVIEW_REQUIRED`): ask for another look.
- User adds `api-break`, discusses the break with tomsch420, resolves the open thread.
