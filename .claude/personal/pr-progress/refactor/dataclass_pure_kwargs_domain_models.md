## Plan
- Commit 1: kw_only=True on the flagged dataclasses in krrood_spatial_math, krrood_compute_resources, krrood_synchronization; keyword constructor calls.
- Commit 2: `*` on the flagged methods; keyword call sites in every package, doc and test.
- Optional commit 3: krrood check findings on lines commits 1-2 touch.

## Done
- Bootstrap 27a7a243ee pushed to work.
- Survey: 10 positional dataclasses, 38 positional methods (krrood check --all-lines).

## Next
- Commit 1 (fields), after the user approves its commit and push.
