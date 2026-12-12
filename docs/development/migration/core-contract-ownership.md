# Core contract implementation layout

This integration change reorganizes existing Core implementations behind their
current import and serialization contracts. Program artifacts and compilation
evidence remain Core-owned. Runtime and Compiler continue to consume the same
backend-neutral data and verify their respective execution and lowering facts.

| Area | Implementation ownership |
| --- | --- |
| Program artifacts | `core/artifacts/program/` separates versioned envelopes, common validation, artifact binding, and decoding. The protected `_artifacts.py` surface forwards existing imports, and the new implementation paths carry the same ownership protection. |
| Compilation evidence | `core/artifacts/compilation/` separates the four versions, shared validation, and JSON dispatch. Each version retains its exact field sets, failure behavior, and identity algorithm. |
| Target capabilities | `core/targets/` owns the model and matching implementation. The matcher depends on the model, and `core.target_capabilities` exposes the same entry points. |
| Topology identity | Core owns the canonical evidence fingerprint. Compiler routing and Core evidence verification derive the same digest from the same ordered input. |
| Packed population counter | The source-reference implementation lives next to its existing tests and frozen corpus. |

Verify existing public import names, Python type identities, and both accepted
and rejected artifact fixtures. Existing v1 through v4 evidence fixtures remain
the source of expected bytes and digests. The old module locations continue to
resolve documented and serialized values. Compiler still validates numerical
witnesses, and Runtime still governs executable artifact admission.
