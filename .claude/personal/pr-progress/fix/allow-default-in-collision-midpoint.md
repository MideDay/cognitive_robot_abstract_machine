### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state`: `lower + upper / 2` -> `(lower + upper) / 2` (lost parentheses from 5ff6e4a383)
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- Branch from origin/main 38e92ca714; ORM interfaces regenerated for it
- Test `TestDefaultStateOfRobot` failed before the fix (13/17 PR2 DOFs off centre); after the fix all 59 tests in test_collision_matrix.py pass
- Fix + `-> None` + docstring; krrood format clean
- `krrood check --since origin/main`: one violation, `world` is positional (the plan left it for cram2 #1084)

### Next
- User decides: make `world` keyword-only here (same lines as #1084) or leave it
- Commit/push only when the user asks; draft PR body with label bug-fix
