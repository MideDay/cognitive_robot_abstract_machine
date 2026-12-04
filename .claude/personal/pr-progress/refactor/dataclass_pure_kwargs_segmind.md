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
- PR text: `~/.claude/plans/keyword-only-segmind.files/pr_body.md`.

### Next
- Push (asking first); main moved 33 commits, merge probe clean, segmind untouched upstream.
- User opens the draft PR; then `plan.item_bootstrap update --pull-request-number`.
