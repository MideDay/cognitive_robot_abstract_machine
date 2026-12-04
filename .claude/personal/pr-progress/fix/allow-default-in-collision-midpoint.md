### Plan
- Fix `AllowDefaultInCollision.set_robot_to_default_state` midpoint (`(lower + upper) / 2`), `world` keyword-only as in cram2 #1084
- Leave `has_position_limits` (`or` vs `and`) out; it needs the author's decision

### Done
- cram2 #1134 ready; labels bug-fix + api-break set
- Approved by LucaKro (semDT code owner) and J-Schaefer; no review comments
- Main merged in (39802fea54); semDT CI failed: new test called get_semantic_annotations_by_type positionally
- Fixed by keyword in fc174ce55a, pushed 2026-12-04; CI all green at fc174ce55a, still APPROVED, merge state CLEAN

### Next
- Merge is the user's / maintainers'
