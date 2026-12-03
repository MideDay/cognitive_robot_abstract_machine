# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 at `d9c271e27c`: commits 4 `a661897604` (renames krrood check reports) and 5 `d9c271e27c` (lidar test stand-ins keyword-only) pushed 2026-12-03; merge probe clean against main `7c9c03dc6e`, whose new commits use none of the old names.

## Done
- CI on `394c5c706e`: 25 pass; small_packages failed only at its rule check, on the 23 naming violations.
- Renames chosen by the user, committed as 4: from_source/from_simulated_source, WorldSynchronizer.from_world, SimulatorModelNames.element_name, entity_id in the World *_by_id lookups, add_object(stored_object=), from_/to_ for the plotting and experiment constructors.
- Locally: `krrood check --since 38e92ca714` clean; import sweep = baseline (81); mypy unchanged apart from the renamed names; ORM interfaces identical.

## Next
- Read CI on `d9c271e27c`; small_packages should now pass its rule check and run its tests.
- Untouched open points: soft parts' setup returns None; `lower_limit + upper_limit / 2`; unused `get_collision_fk` and `ProcthorBox`.

