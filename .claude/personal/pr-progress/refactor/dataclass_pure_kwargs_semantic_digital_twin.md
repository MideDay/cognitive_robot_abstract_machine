# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 at `394c5c706e` (fields, methods, commit 3 docstrings and type hints); no local test runs for this PR.

## Done
- Commit 3 `394c5c706e` pushed to `work` by the user on 2026-12-03; merge probe against main `90394b0ff9` clean.
- Before the push, CI on `bf31f1803c`: everything passed apart from small_packages' rule check, which commit 3 addresses.

## Next
- Read CI on `394c5c706e`; small_packages should pass its rule check now.
- Open questions: SoftArm/SoftEndEffector setup returns None; `lower_limit + upper_limit / 2` in AllowDefaultInCollision; unused `get_collision_fk` and `ProcthorBox`.

