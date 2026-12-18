**Plan**
- Make `AllowCollisionForBodies` keep the bodies it was given, and get it into cram2 main.

**Done**
- Fix pushed to `work` in two commits: the second gives the rule its own required `bodies` field (renamed from `allowed_collision_bodies`); `test_collision_checking` passes.
- Checked by hand between two processes over ROS: rule sent live, later model change, late joiner.
- PR cram2 #1270 opened by the user at 9b98510e9b, ready for review; benchmark showed no slowdown.

**Next**
- CI of #1270 is green at 9b98510e9b (coraplex passed on its re-run); handle the reviews (ichumuh, LucaKro requested).
- Report the flaky coraplex test to its author: `test_choosing_among_detected_objects.py`, the simulated 40 s limit races the detection thread.
- Raise the API break with the semantic_digital_twin code owners or in Cramgineers before requesting review.
- Tell Jeroen: the DAiSy cable demo has to pass `bodies=`, and its rule starts to have an effect.
