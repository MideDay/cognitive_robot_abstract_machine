**Plan**
- Grasp with virtual pads on the DAiSy's fingers, so the grasp point lies between the gripping surfaces.
- Leave the pads out of collision checking; the fingertip meshes stay checked.

**Done**
- Both are on the fork at 5c0d2308cb, merged with cram2 main 22171138c3 (2026-12-18).
- The DAiSy, grasp, coraplex and giskardpy tests pass on that commit; the MuJoCo tests only run in CI.
- The PR title and description are written.

**Next**
- The user opens the draft PR against cram2 main.
- Read the first CI run, the MuJoCo tests in particular.
- Try one slow grasp on the real DAiSy, and discuss the changed grasp point with the code owners, before requesting review.
