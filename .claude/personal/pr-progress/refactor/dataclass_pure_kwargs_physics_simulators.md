## Plan
- Make physics_simulators' 7 dataclasses `kw_only=True` and its 47 methods (plus 23 test methods) keyword-only, with the callers in semDT, cramph, giskardpy, coraplex and experiments (item physics-simulators of plan keyword-only-migration).
- Plan, decisions and helpers: `~/.claude/plans/keyword-only-physics-simulators.md`, `.files/` next to it.

## Done
- 2026-11-27: fields `2034c6480f`, methods `61774ad5fc` (`simulator_callback` marked `@called_positionally`), check fixes `41057ec89c`.
- 2026-12-03 resolve (the branch had stalled 393 commits behind main with no PR): merged main `38e92ca714` as `33838de921` (clean; no line main added calls a migrated name positionally), and `620a713174` makes the dependency `krrood-core>=26.11.0` (main's version tests require the imported krrood-* distribution at the current version). Pushed to `work`, head `620a713174`; nothing stacked on it.
- Read 2026-12-03 on the tree of `620a713174`: positional checkers 0 new findings; `krrood check --since origin/main` clean; version tests pass except segmind's, caused by a git-ignored generated ORM file locally (passes on clean main). Tests with CI=true: physics_simulators 25, cramph pacer 12, semDT adapters 54, multi_sim 41, robots 53, giskardpy 1+2, coraplex 1, experiments live session 15 - all pass. No CI has run (no PR).

## Next
- The user opens the draft PR from `.files/pr_body.md` (updated for krrood-core) and adds `api-break`; then record its number with `plan.item_bootstrap update --pull-request-number`.
- Ask whether the never-constructed `MujocoRenderer` can be removed (separately).
