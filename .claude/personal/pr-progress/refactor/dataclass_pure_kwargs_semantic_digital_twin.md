# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- Resolve (2026-12-03): replay both commits onto main `38e92ca714` (35 merged PRs; the merge probe of `cf65425f18` conflicts), keeping main's side of each conflict hunk and rerunning the catch-up codemods over main's new code.
- Fix the krrood CI failure: `test/krrood_test/test_rustworkx_utils/test_mesh_three_graph_visualizer.py` builds semDT's `PrefixedName` and `ShapeCollection` positionally; also sweep every krrood_test file that imports semDT.
- Static checks (0 positional, `unit_losses`, mypy `call-arg` diff with `--check-untyped-defs`, merge probe); no local pytest batches for this PR. Then ask before force-pushing.

## Done
- CI attempt 2 at `cf65425f18` read: experiments passed; krrood 20 failed in the mesh visualizer test (`PrefixedName.__init__() takes 1 positional argument`); small_packages' rule check red as before (user's call).
- Upstream reviews: LucaKro, ichumuh, tomsch420 approved, no unresolved threads; 7 requested code owners have not reviewed (review decision REVIEW_REQUIRED).

## Next
- Replay, fix, check, then ask before the force-push; the PR stays ready (not promoted, marked ready by the user).
