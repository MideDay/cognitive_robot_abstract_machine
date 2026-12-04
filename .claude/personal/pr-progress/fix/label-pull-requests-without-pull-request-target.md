## Plan
- Replace the `pull_request_target` labeler (blocked by GitHub's default policy since 2026-12-02, every run `startup_failure`) with `workflow_run`: `pr_labeler.yml` removed, `pr_api_break_label.yml` renamed `pr_label.yml`, which runs `actions/labeler@v7 pr-number:` and adds `api-break`.

## Done
- 2026-12-04: commit `f2a7c9ec83`, pushed to `work`; actionlint clean. Verified on the fork (default branch switched temporarily, test PR MideDay#2 got `Cramph` + `api-break`; cleaned up, default back to `main`, cloned labels left in the fork).
- Draft PR cram2 #1150 opened; label `bug-fix` to be set by someone with label rights.

## Next
- User marks #1150 ready; after merge, check the next push to any open PR gets its file labels.
