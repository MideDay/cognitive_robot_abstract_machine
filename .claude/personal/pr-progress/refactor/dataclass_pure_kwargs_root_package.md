Plan
- Make the root package's and the top-level test helpers' dataclasses kw_only and their method parameters keyword-only
- Keywordize every call site in every package, tests included
- Format with krrood format, check changed lines with krrood check, run the affected tests

Done
- Codemod (scratch, not committed) converted 66 dataclasses and methods, and keywordized their call sites repo-wide
- Hand fixes: answer_query is @called_positionally (ROS ActionServer callback); OrmBuild.stated_on calls; setup_workspace.py docstring, return annotations, future import; two docstrings shortened to 4 prose lines
- Tests green: root package 88 passed; cramph and giskardpy/coraplex JSON round trips 57 and 200 passed; coraplex plan statechart 16 passed; sdt ROS publishers 49 passed; giskardpy gripper + franka 12 passed, 1 skipped
- Nothing committed or pushed yet

Next
- Ask the user: commit (split into fields / methods / check fixes as the standing rule says) and push to work
- User opens the draft PR with api-break; description states the break and the migration
