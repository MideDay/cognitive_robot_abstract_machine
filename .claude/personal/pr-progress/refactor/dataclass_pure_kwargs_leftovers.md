Plan
- Convert what the migrated packages still take positionally: krrood core and its tests, the krrood spatial-math and synchronization tests, robokudo tests (hand-migrated), giskardpy tests, then semDT tests, cramployer tests, scripts/sync_version.py and test/living_worlds.py.
- Checker fixtures stay positional. #1182 (probabilistic_models) is left alone.
- One PR, one commit group per package.

Done
- Plan approved; branch refactor/dataclass_pure_kwargs_leftovers cut from origin/main (1474fe53d0).
- Bootstrap commit 8eddad9698 pushed to the fork (work).

Next
- User opens the draft PR (api-break) and gives its number.
- Record the bootstrap with plan.item_bootstrap.
- Start the krrood commit group, tests first.
