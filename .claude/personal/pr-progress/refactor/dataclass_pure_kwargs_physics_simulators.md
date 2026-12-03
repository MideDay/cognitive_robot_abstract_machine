## Plan
- Make physics_simulators' 7 dataclasses `kw_only=True` and its 47 methods (plus 23 test methods) keyword-only, with the callers in semDT, cramph, giskardpy, coraplex and experiments (item physics-simulators of plan keyword-only-migration).
- Plan, decisions and helpers: `~/.claude/plans/keyword-only-physics-simulators.md`, `.files/` next to it.
- Resolve 2026-12-03: the branch stalled 393 commits behind main (`38e92ca714`) with no PR open. Merge main (probe: clean), recheck positional callers, krrood check and the affected tests on the merged tree, push, then the user opens the draft PR.

## Done
- Pushed to `work` 2026-11-27, head `41057ec89c`: fields `2034c6480f`, methods `61774ad5fc` (`simulator_callback` marked `@called_positionally`; physics_simulators now depends on `krrood>=26.10.0`, user approved), check fixes `41057ec89c`.
- 2026-12-03: merge probe against main `38e92ca714` clean; no line main added since `bae41bf22c` calls a migrated physics_simulators name positionally. No PR on the fork or upstream.

## Next
- Merge main, run the positional checkers, `krrood check --since origin/main` and the test batches on the merged tree; ask, commit, push.
- The user opens the draft PR from `.files/pr_body.md` and adds `api-break`.
- Ask whether the never-constructed `MujocoRenderer` can be removed (separately).
