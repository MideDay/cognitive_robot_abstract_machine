## Plan
- Commit 2: `*` on experiments' 225 positional methods, keywords at call sites (in the working tree, tests running: `runs/methods1`).
- Commit 3 (optional): krrood check fixes on the touched lines.
- Then ask to push to `work`; user opens the draft PR from `~/.claude/plans/keyword-only-experiments.files/pr_body.md` (api-break, maintenance).
## Done
- Branch `refactor/dataclass_pure_kwargs_experiments` from main 0964c66047 (local, not pushed by user's choice).
- Commit 1 `512aaaddf2`: 187 dataclasses kw_only, 0 positional fields left.
- Methods: codemod + hand fixes (Enum classmethods `ConditionKind.of`, `ConstantCondition.stated_by`; `pool.submit` passes keywords to `_process_room_shard`). Checker: 0 left; mypy no new errors.
## Next
- Read `runs/methods1`; compare any failure against main.
