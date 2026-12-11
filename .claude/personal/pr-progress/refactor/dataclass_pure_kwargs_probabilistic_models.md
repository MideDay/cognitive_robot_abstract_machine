### Plan
1. Commit 1: dataclass fields keyword-only; commit 2: method parameters keyword-only; commit 3: `krrood check` fixes.
2. Branch `refactor/dataclass_pure_kwargs_probabilistic_models`; ask before every commit and push.
3. Verify: positional checkers, mypy, tests in capped batches against a baseline.

### Done
- Draft cram2 #1182 at `adf13c8bf9`, same on `work`, merge probe clean against main `1474fe53d0` (read 2026-12-10).
- Description corrected; the user's two review comments answered (widget nesting; repeated decorator removed).
- `krrood check --since origin/main` clean; learning tests pass at `adf13c8bf9`, `experiments` tests at `1ff2979aac`.

### Next
- CI has not run: drafts run no CI here, so the test matrix and CI's rule check first run when the user marks it ready.
- LucaKro's review shows approved at `1ff2979aac`, but GitHub reads `REVIEW_REQUIRED`: ask for another look.
- The user adds `api-break` (`maintenance` is set), discusses the break with tomsch420 and resolves the two threads.
- Check whether main moved (`basstler.sh stack merge-probe`) before anything else.
  Read 2026-12-11 at `adf13c8bf9`: main still `1474fe53d0`, merge probe CLEAN. The widget thread (`variable_constraint_widget.py:403`) is resolved; the duplicate-decorator thread is still open.

Resume: helpers and run logs in `~/.claude/plans/keyword-only-probabilistic-models.files/` (`run_batches.sh` for
probabilistic_models and krrood, `run_experiments.sh` for experiments, `scan.py` for positional calls from main).
