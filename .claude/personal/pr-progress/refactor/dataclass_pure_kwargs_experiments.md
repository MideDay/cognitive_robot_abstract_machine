## Plan
- User opens the draft PR on cram2 from `refactor/dataclass_pure_kwargs_experiments` with `~/.claude/plans/keyword-only-experiments.files/pr_body.md` (api-break, maintenance).
- Then: `plan.item_bootstrap open` (--plan keyword-only-migration --item experiments --branch refactor/dataclass_pure_kwargs_experiments --base main --pull-request-number <n>) and `record --status "in progress"`; give the plan-site page.
## Done
- Pushed to `work` 2026-12-04, head `a00fe374e3` on main 0964c66047: fields `512aaaddf2`, methods `266ff45eeb`, krrood-check fixes + 8 approved renames `a00fe374e3`.
- 596 tests pass with CI=true (`runs/commit3`; shelves batch needs MEM=6G). krrood check --since clean; mypy no new errors.
- Merge probe CLEAN against cram2 main b48f5d64be; main's 9 newer commits don't touch experiments.
## Next
- Wait for the PR number; before review, rerun the merge probe and check main for new experiments changes (catch-up codemods in the .files folder).
