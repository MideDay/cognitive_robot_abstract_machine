### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state` midpoint (`(lower + upper) / 2`), `world` keyword-only as in cram2 #1084
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- cram2 #1134 open, marked ready, head 9123d1a641
- CI all green at 9123d1a641 (CI matrix, examples/demos, docs, find-api-breaks); workflow set label api-break

### Next
- User adds label bug-fix
- Discuss the api-break with semDT code owners (@ichumuh, @tomsch420, @LucaKro); then review
