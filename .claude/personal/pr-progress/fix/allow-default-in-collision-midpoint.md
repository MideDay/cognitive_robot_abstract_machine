### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state` midpoint (`(lower + upper) / 2`), `world` keyword-only as in cram2 #1084
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- Commit 9123d1a641 pushed to work/fix/allow-default-in-collision-midpoint (from origin/main 38e92ca714)
- 59/59 in test_collision_matrix.py pass at 9123d1a641; krrood check --since origin/main clean
- Draft PR body: /tmp/claude-1000/s/516744998030/scratchpad/pr_body.md (labels bug-fix, api-break)

### Next
- User opens the draft PR from the fork; discuss the api-break with the semDT code owners
