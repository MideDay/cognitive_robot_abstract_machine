Plan
- Convert what the migrated packages still take positionally, one commit group per package, local commits only until the user says push.
- Checker fixtures stay positional (test/krrood_test/test_development_tools/dataset). PR #1182 files are untouched (checked against its file list).

Done (local commits on refactor/dataclass_pure_kwargs_leftovers, nothing pushed)
- Scaler test now passes factor by keyword (own commit). generated_module.py left as is: the generator emits bare @dataclass.
- 8eddad9698 bootstrap. 1aacd882b3 krrood keyword-only (code generation, EQL/RDR, plugin sample and README, test datasets, spatial math and synchronization tests). 49176f26aa robokudo test methods. d433a50e7b giskardpy tests. 589581e176 semDT tests, cramployer tests, scripts/sync_version.py, test/living_worlds.py.
- Tests run: krrood_test all directories pass, including test_class_diagram after the Scaler fix. Spatial math and synchronization pass. cramployer 81 pass. robokudo 1160 pass; storage 8 pass with a capped mongo:7; the rest fail on missing ROS packages. semDT 86 pass; the rest need ROS packages.

Next
- Giskardpy tests cannot run here (json_msgs missing).
- origin/main moved to 8ae030f034; branch base is 1474fe53d0. Rebase before the PR if the user wants.
- Then the user opens the draft PR (api-break), gives its number, and plan.item_bootstrap record runs.

For the PR description
- test_call_signature.py: test_a_class_is_called_without_self now passes factor by keyword, because Scaler is keyword-only. Its expected binding is unchanged.
- Proposed follow-up, not done: a plain (non-dataclass) fixture with a positional __init__ to keep covering the positional class-call path. Scaler.scale keeps its @called_positionally marker (from main) because the test calls it with self positionally.
