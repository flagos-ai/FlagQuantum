# FlagQuantum Capability Matrix

This page is an index, not a second capability database.

| Capability class | Authoritative source | Meaning |
| --- | --- | --- |
| Product capabilities and maturity | [`capability-maturity.toml`](../../config/capability-maturity.toml) | Machine-validated user goals, maturity, examples, support boundaries, and evidence; see the [generated capability catalog](../generated/CAPABILITIES.md) |
| Stable Python API | [`public_api_v1.json`](../public_api_v1.json) | Importable and covered by the stable API contract test |
| Operators and backend lowerings | [`operator_manifest.json`](../operator_manifest.json) | Registered executable lowering; see the [generated table](../generated/OPERATOR_CAPABILITIES.md) |
| Runtime evidence fields | [`runtime_contracts.schema.json`](../runtime_contracts.schema.json) | Typed/versioned vocabulary, not proof a run occurred |
| Measured benchmark evidence | [`artifacts/benchmarks/`](../../artifacts/benchmarks/) | Audited artifacts with provenance; plans and fixtures are excluded |
| External baseline comparison | [`contracts/cudaq-parity-matrix.toml`](../../contracts/cudaq-parity-matrix.toml) | CUDA-Q capability baseline with a per-row FlagQuantum verdict; see the [generated scoreboard](CUDAQ_PARITY_MATRIX.md) and the [recorded baseline](../development/CUDAQ_PARITY_BASELINE.md) |
| QEC symbol-level alignment | [`contracts/qec-cudaq-alignment-checklist.toml`](../../contracts/qec-cudaq-alignment-checklist.toml) | Which CUDA-Q QEC surface each error-correction row lines up with and what is missing; see the [reading](../development/QEC_CUDAQ_ALIGNMENT.md) |
| Supported Python/dependencies | [`pyproject.toml`](../../pyproject.toml) | Installable support range and dependency groups |

## Current claim boundary

Local execution, registered lowering support, distributed development probes,
and release-grade scalability are separate claims. A `yes` in the generated
operator table only proves a lowering is registered. Distributed or accelerator
claims additionally require runtime-generated evidence accepted by benchmark
audit and release policy.

Planned capabilities belong in roadmap documents labeled **future intent**.
They do not appear as supported rows here until executable manifests and tests
exist.

Unpromoted implementation evidence: the experimental
[Jiuding CPU adapter guide](../guides/JIUDING.md) links its concrete task journey
and limits. Its [Bell-state task record](../../artifacts/validation/jiuding_bell_cpu_20260909.json)
is development evidence, not a new supported row or a capability promotion.
