### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state` midpoint (`(lower + upper) / 2`), `world` keyword-only as in cram2 #1084
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- Draft PR cram2 #1134 opened from work/fix/allow-default-in-collision-midpoint at 9123d1a641
- 59/59 in test_collision_matrix.py pass at 9123d1a641; krrood check --since origin/main clean

### Next
- User adds labels bug-fix + api-break (no label rights for MideDay on cram2)
- Discuss the api-break with semDT code owners (@ichumuh, @tomsch420, @LucaKro) before review
- Watch CI once the user marks it ready
