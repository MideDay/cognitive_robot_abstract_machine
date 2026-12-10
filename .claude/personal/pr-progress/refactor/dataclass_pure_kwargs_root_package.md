Plan
- Make the root package's and the top-level test helpers' dataclasses kw_only and their method parameters keyword-only
- Keywordize every call site in every package, tests included
- Format with krrood format, check changed lines with krrood check, run the affected tests

Done
- Three commits on refactor/dataclass_pure_kwargs_root_package, pushed to work (the fork): e5f64dda19 fields, 9fbd876a25 methods; b164f956c5 merges main (conflicts in the ORM helpers resolved by taking main's side and reapplying the keyword-only edits)
- Merge fixes: OrmBuild.builds and OrmBuild.stated_on calls keywordized; setup_workspace.py return annotations restored; generated ORM regenerated
- Tests green on b164f956c5: root package 89; cramph 1022 passed, 2 skipped; giskardpy motion statechart round trips 143; giskardpy ROS round trips 19; coraplex plan round trips and statechart 81; krrood check since origin/main passes
- Draft PR #1179 open against cram2 main (https://github.com/cram2/cognitive_robot_abstract_machine/pull/1179); labels api-break and maintenance not set (no label permission), to be added by the user

Next
- Add the api-break and maintenance labels to #1179 (or ask a maintainer)
- Discuss the break with the code owners in .github/CODEOWNERS before review
- Then record the plan item's bootstrap with its PR number
