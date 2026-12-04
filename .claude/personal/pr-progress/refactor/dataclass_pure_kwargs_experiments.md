## Plan
- Commit 1: `kw_only=True` on experiments' 187 positional dataclasses (src + tests), keywords at every constructor call (codemod `kwonly_dataclasses.py`, retargeted copy in `~/.claude/plans/keyword-only-experiments.files/`).
- Commit 2: `*` on its 225 positional methods, keywords at call sites; `@called_positionally` for foreign callers.
- Commit 3 (optional): krrood check fixes on the touched lines.
- Unimportable modules by hand: robocasa_set_export.py, robocasa_kitchen_demo.py, ormatic_experiments/maintainability.py, live_session cell_scripts.
- Verify: positional checker reports 0; ast-parse; mypy --check-untyped-defs diff vs baseline; test/experiments_test with CI=true in a capped scope.
- Ask before every commit and push; push to `work` only; user opens the draft PR (api-break).
## Done
- Branch cut locally from main 0964c66047; nothing committed or pushed (user's choice).
## Next
- Run the fields codemod.
