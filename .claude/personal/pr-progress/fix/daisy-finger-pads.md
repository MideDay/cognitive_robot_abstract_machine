**Plan**
- Grasp with virtual pads on the DAiSy's fingers, so the grasp point lies between the gripping surfaces.
- Leave the pads out of collision checking; the fingertip meshes stay checked.

**Done**
- Both are on the fork at 5c0d2308cb, merged with cram2 main 22171138c3 (2026-12-18).
- The DAiSy, grasp, coraplex and giskardpy tests pass on that commit. No test puts the DAiSy in MuJoCo: those tests run only in CI and only with Tracy.
- Draft PR cram2 #1268 is open (2026-12-18).

**Next**
- Read the first CI run once the PR is marked ready; drafts run no tests.
- Try one slow grasp on the real DAiSy, and discuss the changed grasp point with the code owners, before requesting review.
