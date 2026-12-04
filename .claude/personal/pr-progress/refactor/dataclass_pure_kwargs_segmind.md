### Plan
1. Commit 1: fields keyword-only; commit 2: methods keyword-only; commit 3: `krrood check` fixes.
2. Verify, then push to `work` (ask first) and let the user open the draft PR with `api-break`.

### Done
- Base cram2 main `16e0ab6268`; bootstrap `17cc0a8683` pushed to `work`.
- `6f80f16917` fields (40 dataclasses), `3d98d37067` methods (94; `pause_resume` is `@called_positionally`;
  `objects_to_check` -> `tracked_objects`, user approved), `4454298161` check fixes (renames `of`,
  `of_every_kind`, `with_object_tracker`).
- Unused methods are kept and noted in the PR (user decision).
- At `4454298161`: segmind tests 121 passed, 1 skipped (montessori replay, too slow); the two coraplex bullet demo
  tests pass; `krrood check` and positional checkers clean; mypy shows no new error.
- Merged cram2 main `3cb68b75d4` as `6fd9a96e16` (no conflicts); ORM regenerated, checks clean, same test results.
- PR text: `~/.claude/plans/keyword-only-segmind.files/pr_body.md`.
- Pushed `6fd9a96e16` to `work`; cram2 main had no newer commit.
- Merged cram2 main `dbb036ec9b` (with #1147) as `99c4fbfc31`: no conflicts, no catch-up fix needed; `krrood check` and positional checkers clean; same test results; PR statistics unchanged.
- Pushed `99c4fbfc31` to `work`; merge probe against cram2 main `b48f5d64be` clean.
- Opened draft PR cram2 #1152 (user asked) and recorded it in the plan.

### Next
- Check CI and the `api-break` label on #1152.
- User talks the break over with the code owners before requesting review.
