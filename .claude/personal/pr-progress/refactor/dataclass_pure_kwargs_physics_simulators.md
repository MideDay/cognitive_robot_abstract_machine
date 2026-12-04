## Plan
- Make physics_simulators' 7 dataclasses `kw_only=True` and its 47 methods (plus 23 test methods) keyword-only, with the callers in semDT, cramph, giskardpy, coraplex and experiments (item physics-simulators of plan keyword-only-migration).
- Plan, decisions and helpers: `~/.claude/plans/keyword-only-physics-simulators.md`, `.files/` next to it.

## Done
- 2026-11-27: fields `2034c6480f`, methods `61774ad5fc` (`simulator_callback` marked `@called_positionally`), check fixes `41057ec89c`; main merged twice (`33838de921`, `f0f8063104`) and the dependency made `krrood-core>=26.11.0` (`620a713174`).

- 2026-12-04: the branch conflicted with main again (main made `step_simulation(duration=)` keyword and renamed `element_names.of`); merged main `1135480d48`, keeping main's lines plus `joint_name=`/`actuator_name=`. Pushed to `work`.
- Read 2026-12-04 at `f0f8063104`: merge probe CLEAN against main `1135480d48`; `krrood check --since origin/main` exit 0; tests with CI=true, ORM regenerated: physics_simulators 25, cramph pacer 12, semDT adapters 54, multi_sim 41, robots 53, giskardpy 1+2, coraplex 1, experiments live session 15 - all pass. No CI has run (no PR).

## Next
- The user opens the draft PR from `.files/pr_body.md` (updated for krrood-core) and adds `api-break`; then record its number with `plan.item_bootstrap update --pull-request-number`.
- Ask whether the never-constructed `MujocoRenderer` can be removed (separately).
