### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state` midpoint (`(lower + upper) / 2`), `world` keyword-only as in cram2 #1084
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- cram2 #1134 ready, head 9123d1a641; CI all green at 9123d1a641
- Approved by LucaKro (semDT code owner) and J-Schaefer; no review comments
- merge-probe CLEAN into origin/main 4bc15fa959 (2026-12-03)

### Next
- User adds label bug-fix (only api-break set)
- Merge is the user's / maintainers'
