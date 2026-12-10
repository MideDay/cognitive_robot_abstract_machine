## Plan
- User opens the draft PR on cram2 from `refactor/dataclass_pure_kwargs_experiments` with `~/.claude/plans/keyword-only-experiments.files/pr_body.md` (api-break, maintenance).
- Then: `plan.item_bootstrap open` (--plan keyword-only-migration --item experiments --branch refactor/dataclass_pure_kwargs_experiments --base main --pull-request-number <n>) and `record --status "in progress"`; give the plan-site page.
## Done
- Fields `512aaaddf2`, methods `266ff45eeb`, krrood-check fixes + 8 approved renames `a00fe374e3`.
- 2026-12-10: merged cram2 main as `3b6fc251b7` (pushed to work); conflict in confidence_model.py kept both keyword sides; krrood check --since origin/main clean.
- pr2_controllers_msgs now built in ~/workspaces/cram (source its install for tests/ORM); ORM regenerated.
## Next
- Read test run `runs/merged` (shelves batch still to run with MEM=6G once memory frees).
