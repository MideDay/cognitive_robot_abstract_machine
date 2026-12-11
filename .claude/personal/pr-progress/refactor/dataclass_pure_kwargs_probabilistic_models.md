### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182; head `d9770c20a3` on `work` (coraplex caller fix on top of `adf13c8bf9`).
- Description corrected; both user review comments answered.
- Local CI matrix with the cram ROS workspace sourced: coraplex positional `successors` calls fixed; grasp-watching 22 passed. Other failures are environment (Mongo, gazebo, usd-core, `argcomplete`) or predate the PR.

### Next
- Merge conflict: main moved to `3c99a255ae`; one hunk in `causal_structure/learning.py` (`PeterClarkStructureLearner` vs main's new `HasIndependenceTest`). Not resolved yet.
- CI has not run: drafts run no CI here, so it first runs when the user marks the PR ready.
- LucaKro's approval predates later pushes (`REVIEW_REQUIRED`): ask for another look.
- User adds `api-break`, discusses the break with tomsch420, resolves the open thread.

Resume: helpers and run logs in `~/.claude/plans/keyword-only-probabilistic-models.files/`.
