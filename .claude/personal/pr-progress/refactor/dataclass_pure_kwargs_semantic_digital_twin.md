# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 at `394c5c706e` (fields, methods, commit 3 docstrings and type hints); no local test runs for this PR.

## Done
- Commit 3 `394c5c706e` pushed to `work` by the user on 2026-12-03; merge probe against main `90394b0ff9` clean.
- Before the push, CI on `bf31f1803c`: everything passed apart from small_packages' rule check, which commit 3 addresses.

## Next
- CI on `394c5c706e`: 25 pass; small_packages fails only at its rule check on the 23 naming violations (renames need the user's approval), so its tests never run.
- Open questions: SoftArm/SoftEndEffector setup returns None; `lower_limit + upper_limit / 2` in AllowDefaultInCollision; unused `get_collision_fk` and `ProcthorBox`.

