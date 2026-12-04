### Plan
1. Commit 1: fields keyword-only; commit 2: methods keyword-only; commit 3: `krrood check` fixes.
2. Verify, push to `work` (ask first), watch CI on cram2 #1152 until it is merged-ready.

### Done
- `6f80f16917` fields (40 dataclasses), `3d98d37067` methods (94; `pause_resume` is `@called_positionally`;
  `objects_to_check` -> `tracked_objects`, user approved), `4454298161` check fixes (renames `of`,
  `of_every_kind`, `with_object_tracker`).
- Merged cram2 main up to `dbb036ec9b` as `99c4fbfc31` (pushed to `work`); local tests, `krrood check` and
  positional checkers passed there.
- PR cram2 #1152 opened, recorded in the plan, marked ready for review by the user; `api-break` label set.
- Unused methods are kept; their PR description section was removed (user request).
- 2026-12-04 at `99c4fbfc31`: merge probe against cram2 main `b48f5d64be` clean; all CI checks passed except
  `experiments`, cancelled at the 60 min limit with 470 of 486 passed, 0 failed (run 47362345346, job 145145015908).
  Slow runner: dependency install and ORM build there took about 4x as long as in the main run of the same day.
- 2026-12-04 17:29 (user asked): merged cram2 main `b48f5d64be` as `4d87d66b73` (no conflicts), ORM regenerated,
  `krrood check` and positional checkers clean, local tests not rerun; pushed to `work`, CI restarted.

### Next
- Check the CI of `4d87d66b73` (CI run 47376441396), above all the `experiments` job.
- Restart the watcher if wanted: `python3 ~/.claude/plans/keyword-only-segmind.files/watch_ci.py 1152`.
- User talks the break over with the code owners.
