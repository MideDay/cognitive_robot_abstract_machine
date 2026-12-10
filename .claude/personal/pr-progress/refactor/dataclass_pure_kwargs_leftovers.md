Plan
- Convert what the migrated packages still take positionally: krrood core and tests, krrood spatial-math and synchronization tests, robokudo tests (hand-migrated), giskardpy tests, then semDT tests, cramployer tests, scripts/sync_version.py and test/living_worlds.py.
- Checker fixtures stay positional (test/krrood_test/test_development_tools/dataset/positional_parameters). hand_written_accessors.py, verb_phrase_names.py and docstring_conflicting_module.py wait for a read of their tests.
- #1182 (probabilistic_models) is left alone.
- One PR, one commit group per package. Local commits only until the user says push.

Done
- Branch refactor/dataclass_pure_kwargs_leftovers cut from origin/main (1474fe53d0). Bootstrap commit 8eddad9698 pushed to the fork (work).
- Uncommitted, untested: krrood core keyword-only edits (dataclass_source.py, code-generation exceptions.py, source_emission.py; eql corner_case.py, serialization.py, rdr/exceptions.py).

Next
- Apply scratch kwonly_apply.py to the krrood scope, minus the checker fixtures, after the three test-consumed files are decided.
- Fix call sites: test_corner_case.py, test_serialization.py (record_corner_case), test_dataclass_source.py.
- Format with ruff and docformatter, run krrood check --since origin/main, then test/krrood_test one batch at a time.
