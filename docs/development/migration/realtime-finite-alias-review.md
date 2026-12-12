# Finite historical realtime aliases

Before implementation: replace the formatted dynamic import in remote.realtime
with explicit imports of its five existing historical child modules. Their
module identities, exports and sys.modules aliases are public compatibility
inputs. Bind no child directly to a different module object. Canonical classes
and implementation remain owned by compute.realtime. No wire, contract or API
change is authorized by this cleanup.

The integrated rehearsal verified the complete structure compatibility and
realtime protocol/architecture/feedback suites: 380 passed in 28.56 seconds.
The unchanged messaging contract passed 159 checks. The direct canonical-module
experiment failed six module-identity assertions and was not retained. This
receipt preserves that evidence; explicit paths remove only target ambiguity.
Publication-tree validation follows before commit. No whole-migration claim.


Publication isolation exposed import-order sensitivity: from-import can obtain
parent facade attributes pointing at canonical modules before historical child
modules load. That diagnostic failed one identity assertion (130 passed). Use
five literal import_module calls instead; each resolves the historical child
module explicitly. Do not use parent attributes as evidence of module identity.

Final publication validation: all 131 realtime architecture/protocol/golden-path/feedback tests passed in 0.76s; messaging contract 159 checks passed; Ruff, Black and diffcheck passed. The retained implementation uses literal import_module paths, preserving fresh-process historical module loading. Complete integrated compatibility replay remains separate.
