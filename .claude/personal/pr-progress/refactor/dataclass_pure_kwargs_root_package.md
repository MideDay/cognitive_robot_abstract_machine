Plan
- Make the root package's and the top-level test helpers' dataclasses kw_only and their method parameters keyword-only
- Keywordize every call site in every package, tests included
- Format with krrood format, check changed lines with krrood check, run the affected tests

Done
- Three commits on refactor/dataclass_pure_kwargs_root_package, pushed to work (the fork): e5f64dda19 fields, 9fbd876a25 methods; the check fixes were folded into the method commit
- Codemod (scratch) plus hand fixes: answer_query is @called_positionally; OrmBuild.stated_on and .builds calls; setup_workspace.py docstring, future import, return annotations
- Tests green on 9fbd876a25: root package 88; cramph round trips 57; giskardpy/coraplex round trips 200; coraplex plan statechart 16; sdt ROS publishers 49; giskardpy gripper + franka 12 passed, 1 skipped
- Draft PR not opened yet: the user opens it (https://github.com/MideDay/cognitive_robot_abstract_machine/pull/new/refactor/dataclass_pure_kwargs_root_package)

Next
- User opens the draft PR with api-break and maintenance labels; description from scratch file pr_body.md
- Discuss the break with the code owners in .github/CODEOWNERS before review
- Then record the plan item's bootstrap with its PR number
