# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 is ready for review at `1c987e02dc` on main `38e92ca714`; watch its CI and report each failing job with its log (no local test runs for this PR).
- When main moves: replay with the catch-up codemods and the static checks (ast-parse every touched file), then ask before force-pushing.

## Done
- Resolve 2026-12-03: krrood's CI failure (`test_mesh_three_graph_visualizer.py`, positional `PrefixedName`/`ShapeCollection`) fixed; replayed onto `38e92ca714`: fields `74a9227395`, methods `1c987e02dc` (old head tag `kwonly-semdt-pushed3`).
- Checks at `1c987e02dc`: 0 positional; `unit_losses` empty; mypy `call-arg` diff only the known `Scale`/`connect`; import sweep equals main; ORM interfaces identical.
- Force-pushed with a lease (approved); merge probe at `1c987e02dc` against `38e92ca714`: clean. PR description updated (706 old violations; items main took over dropped).

## Next
- Read the CI on `1c987e02dc`; small_packages' rule check stays red (the user's call). 7 requested code owners have not reviewed yet.
