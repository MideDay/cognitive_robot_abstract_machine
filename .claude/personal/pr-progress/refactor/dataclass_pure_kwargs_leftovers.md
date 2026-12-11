Plan
- Convert what the migrated packages still take positionally, one commit group per package, local commits only until the user says push.
- Checker fixtures stay positional (test/krrood_test/test_development_tools/dataset). PR #1182 files are untouched (checked against its file list).

Done (local commits on refactor/dataclass_pure_kwargs_leftovers, nothing pushed)
- 8eddad9698 bootstrap. 1aacd882b3 krrood keyword-only (code generation, EQL/RDR, plugin sample and README, test datasets, spatial math and synchronization tests). 49176f26aa robokudo test methods. d433a50e7b giskardpy tests. 589581e176 semDT tests, cramployer tests, scripts/sync_version.py, test/living_worlds.py.
- Tests run: krrood_test all directories pass except test_class_diagram/test_call_signature.py::test_a_class_is_called_without_self (Scaler is now keyword-only). Spatial math and synchronization pass. cramployer 81 pass. robokudo 1160 pass; storage 8 pass with a capped mongo:7; the rest fail on missing ROS packages. semDT 86 pass; the rest need ROS packages.

Next
- Decide with the user: test_call_signature Scaler test; generator templates (python_module.py.jinja, function_case.py.jinja) emit bare @dataclass, so test_module_generation rewrites test/krrood_test/dataset/generated_module.py without kw_only.
- Giskardpy tests cannot run here (json_msgs missing).
- origin/main moved to 8ae030f034; branch base is 1474fe53d0. Rebase before the PR if the user wants.
- Then the user opens the draft PR (api-break), gives its number, and plan.item_bootstrap record runs.
