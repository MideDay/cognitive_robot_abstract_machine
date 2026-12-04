## Plan
- Replace the `pull_request_target` labeler (blocked by GitHub's default policy since 2026-12-02, every run `startup_failure`) with `workflow_run`: `pr_labeler.yml` removed, `pr_api_break_label.yml` renamed `pr_label.yml`, which runs `actions/labeler@v7 pr-number:` and adds `api-break`.

## Done
- 2026-12-04: commit `f2a7c9ec83`, pushed to `work`; actionlint clean. Verified on the fork (default branch switched temporarily, test PR MideDay#2 got `Cramph` + `api-break`; cleaned up, default back to `main`, cloned labels left in the fork).
- PR cram2 #1150 opened, marked ready 2026-12-04, label `bug-fix` set, review requested from a code owner.

## Next
- CI read 2026-12-04 at `f2a7c9ec83`: 6 pass, 3 skipped, 20 pending - read again before calling it green.
- After merge, check the next push to any open PR gets its file labels.
