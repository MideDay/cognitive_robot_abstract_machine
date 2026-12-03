# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084: pushed head `394c5c706e`; local commits 4 `a661897604` (renames krrood check reports) and 5 `d9c271e27c` (lidar test stand-ins keyword-only), not pushed.

## Done
- CI on `394c5c706e`: 25 pass; small_packages failed only at its rule check, on the 23 naming violations.
- Renames chosen by the user, committed as 4: from_source/from_simulated_source, WorldSynchronizer.from_world, SimulatorModelNames.element_name, entity_id in the World *_by_id lookups, add_object(stored_object=), from_/to_ for the plotting and experiment constructors.
- Locally: `krrood check --since 38e92ca714` clean; import sweep = baseline (81); mypy unchanged apart from the renamed names; ORM interfaces identical.

## Next
- Ask the user before pushing commits 4 and 5; then read CI.
- Untouched open points: soft parts' setup returns None; `lower_limit + upper_limit / 2`; unused `get_collision_fk` and `ProcthorBox`.

