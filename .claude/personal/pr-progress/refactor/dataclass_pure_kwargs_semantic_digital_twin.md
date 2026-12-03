# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- Push the replay (force-with-lease to `work`, after the user approves) and update the PR description from `pr_body.md`; then read the full CI on the new head.

## Done
- Resolve 2026-12-03: CI attempt 2 at `cf65425f18` showed krrood failing in `test_mesh_three_graph_visualizer.py` (positional `PrefixedName`/`ShapeCollection`); main `38e92ca714` conflicted in 187 files.
- Replayed onto `38e92ca714` (local, not pushed): fields `74a9227395` (75 conflicts), methods `1c987e02dc` (148 conflicts; 3 line-merge syntax breaks fixed). The krrood test is fixed in the fields commit. Old head: tag `kwonly-semdt-pushed3`.
- Checks at `1c987e02dc`: 0 positional (semDT and touched lines); `unit_losses` empty; mypy `call-arg` diff only the known `Scale`/`connect`; import sweep equals main; ORM interfaces identical.

## Next
- Force-push and PR description (the user's approval); read CI on `1c987e02dc`. 7 requested code owners have not reviewed yet.
