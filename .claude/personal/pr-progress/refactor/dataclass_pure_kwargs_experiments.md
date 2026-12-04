## Plan
- Commit 3: renames (user-approved names) + docstrings/type hints on touched lines; in the working tree, tests running: `runs/commit3`.
- Then ask to push to `work`; user opens the draft PR from `~/.claude/plans/keyword-only-experiments.files/pr_body.md` (api-break, maintenance), then record the plan item in progress.
## Done
- Branch `refactor/dataclass_pure_kwargs_experiments` from main 0964c66047 (local).
- Commit 1 `512aaaddf2` fields; commit 2 `266ff45eeb` methods. 596 tests passed on commit 2 (`runs/methods1`, shelves rerun at 6G after OOM at 4G).
- Commit 3 working tree: `krrood check --since 0964c66047` clean; mypy no new errors.
## Next
- Read `runs/commit3`, ask to commit 3, ask to push.
