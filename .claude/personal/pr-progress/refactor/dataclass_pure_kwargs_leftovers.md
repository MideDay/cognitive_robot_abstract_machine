## Plan
- Convert the positional methods and dataclasses left in test/krrood_test (checker fixtures excluded) and test/semantic_digital_twin_test.
- One commit group per package; krrood check fixes on touched lines in a separate commit.
- Out of scope, decided by the user: cramera_bridge, and module-level pytest functions.

## Done
- Branch refactor/dataclass_pure_kwargs_leftovers from main (1065d0b20e), bootstrap commit 5affd1ec1e pushed to work.

## Next
- User opens the draft PR and gives its number; then record the bootstrap.
- Tests first, then the conversion; ask before each commit and push.
