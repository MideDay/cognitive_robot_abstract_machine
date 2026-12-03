### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state`: `lower + upper / 2` -> `(lower + upper) / 2` (lost parentheses from 5ff6e4a383)
- Keep the signature as is; cram2 #1084 makes `world` keyword-only
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- Analysis: PR2 elbow/wrist flex joints land past their lower limit; no open cram2 PR or issue covers this

### Next
- Failing test in test_collision_matrix.py, then the fix
- pre-commit (ruff, docformatter, krrood check)
- Ask the user before commit/push; prepare a draft PR body (labels: bug-fix)
