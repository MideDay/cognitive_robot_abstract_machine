**Plan**
- Make `AllowCollisionForBodies` keep the bodies it was given, and get it into cram2 main.

**Done**
- Fix pushed to `work` in two commits: the second gives the rule its own required `bodies` field (renamed from `allowed_collision_bodies`); `test_collision_checking` passes.
- Checked by hand between two processes over ROS: rule sent live, later model change, late joiner.
- PR description drafted in `~/.claude/plans/pr-allow-collision-for-bodies.md`.

**Next**
- The user opens the draft PR to cram2 main.
- Raise the API break with the semantic_digital_twin code owners or in Cramgineers before requesting review.
- Tell Jeroen: the DAiSy cable demo has to pass `bodies=`, and its rule starts to have an effect.
