### Plan
1. Commit 1: `kw_only=True` on segmind's dataclasses; keyword constructor calls everywhere.
2. Commit 2: `*` on segmind's method parameters (source, tests, scripts); keyword call sites everywhere; `@called_positionally` where a foreign caller passes positionally.
3. Commit 3 (if needed): `krrood check --since origin/main` findings on touched lines.
4. Verify: positional checkers, mypy base vs branch, segmind tests (capped, own ROS domain), coraplex demo, docs.
5. PR text for the user to open as a draft with `api-break`.

### Done
- Local branch from cram2 main `16e0ab6268`; bootstrap `17cc0a8683` pushed to `work`; item recorded in progress.

### Next
- Survey with the positional checkers, then commit 1.
