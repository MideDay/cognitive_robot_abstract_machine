### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- cram2 #1182 merged by tomsch420 on 2026-12-14 as `62273a42f3`; last head `a7f68cf82f` (merge of main `9fe3bb1e82`, probabilistic dropout PR #1188).
- Approvals: tomsch420 on `a7f68cf82f`; LucaKro on the older `1ff2979aac`.
- CI on `a7f68cf82f`: 54 passed, 1 skipped, none failing.
- The fork branch was deleted after the merge.

### Next
- Nothing open on this branch.
