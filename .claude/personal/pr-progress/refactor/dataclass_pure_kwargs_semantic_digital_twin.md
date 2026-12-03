# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 at `bf31f1803c` on main `38e92ca714` (no local test runs for this PR).
- Commit 3 `394c5c706e` (docstrings and type hints on touched lines): local only, not pushed.

## Done
- CI on `bf31f1803c`, read 2026-12-03: 25 pass, 1 skipped; only small_packages fails, at its `krrood check --since HEAD^1` step (656 missing docstrings and type hints), before its tests run.
- Commit 3 committed locally: `krrood check --since origin/main` leaves only the 23 known naming violations; import sweep equals the baseline (81); ORM interfaces identical; mypy adds only the soft_trunk override mismatch.

## Next
- User decides whether to push commit 3, which turns small_packages' rule check green.
- Open questions: SoftArm/SoftEndEffector setup returns None; `lower_limit + upper_limit / 2` in AllowDefaultInCollision; unused `get_collision_fk` and `ProcthorBox`.

