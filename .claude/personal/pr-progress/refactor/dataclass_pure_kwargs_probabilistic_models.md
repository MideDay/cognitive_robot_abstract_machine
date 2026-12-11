### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182; head `a67544198e` on `work`: coraplex caller fix, then merge of main `3c99a255ae` (conflict in `learning.py` resolved).
- Merged tree: probabilistic-models suite 2467 passed, 11 failed (the jax baseline).
- Description corrected; both user review comments answered.
- Local CI matrix with the cram ROS workspace sourced: coraplex positional `successors` calls fixed; grasp-watching 22 passed. Other failures are environment (Mongo, gazebo, usd-core, `argcomplete`) or predate the PR.

### Next
- Experiments tests on the merged tree (run in progress when this note was written).
- PR marked ready 2026-12-11 at `a67544198e`; CI running (krrood jobs passing so far, matrix jobs queued). Local experiments run stopped, not finished.
- LucaKro's approval predates later pushes (`REVIEW_REQUIRED`): ask for another look.
- User adds `api-break`, discusses the break with tomsch420, resolves the open thread.

Resume: helpers and run logs in `~/.claude/plans/keyword-only-probabilistic-models.files/`.
