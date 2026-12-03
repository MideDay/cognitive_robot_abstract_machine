# refactor/dataclass_pure_kwargs_semantic_digital_twin

## Plan
- #1084 at `d9c271e27c`: commits 4 `a661897604` (renames krrood check reports) and 5 `d9c271e27c` (lidar test stand-ins keyword-only) pushed 2026-12-03; merge probe clean against main `7c9c03dc6e`, whose new commits use none of the old names.

## Done
- CI on `394c5c706e`: 25 pass; small_packages failed only at its rule check, on the 23 naming violations.
- Renames chosen by the user, committed as 4: from_source/from_simulated_source, WorldSynchronizer.from_world, SimulatorModelNames.element_name, entity_id in the World *_by_id lookups, add_object(stored_object=), from_/to_ for the plotting and experiment constructors.
- Locally: `krrood check --since 38e92ca714` clean; import sweep = baseline (81); mypy unchanged apart from the renamed names; ORM interfaces identical.

## Next
- CI on `d9c271e27c` (read 2026-12-03): 25 pass incl. small_packages; experiments fails only on a 120 s timeout of `test_entry_point_writes_objects_across_its_own_worker_processes` (43-80 s on earlier runs and main). Locally it passes in 116 s at `d9c271e27c` and 114 s at `394c5c706e`, so commits 4-5 do not slow it; the test sits near its own 120 s limit. Re-run the job only if the user asks.
- Untouched open points: soft parts' setup returns None; `lower_limit + upper_limit / 2`; unused `get_collision_fk` and `ProcthorBox`.

