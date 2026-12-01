# Compiler format ownership

This directory translates stored circuit/component declarations into native IR
and typed Programs. External constructor identifiers are interchange metadata;
they do not define a second runtime or user-facing package. Ecosystem converts
live SDK objects and numerical coefficient payloads before invoking these
owners. Compiler must not execute statevectors, choose backends or import
Algorithms or Simulation to reconstruct a Program.

Use legacy_component_resolution.resolve_component_program with an explicit
factory mapping. Existing legacy_component_library codecs own the wire format.
Individual factory modules validate constructor fields and delegate to shared
register component owners. Exact inverse/control recipes remain scoped to the
factory mapping for one compilation. Unknown same-signature children must be
rejected unless their owner supplies explicit roles and directional Programs.
Do not infer semantics from names, widths, matrices or cost counts.

For packed Hubbard oracles, legacy_hubbard_packed_context.py composes the existing
packed PREPARE/SELECT, Hubbard and block-control dependencies. Its required angles
callback replaces numerical coefficient conversion. Ecosystem's existing packed
entry supplies that callback. Shared signatures and literal SELECT Programs
come from Compiler; no Algorithms object is constructed for parsing.

The scoped Hubbard selection mapping also supplies shared external-control
constructors and exact directional pairs. Negative, grouped, shaped and packed
controls reuse the existing predicate owners; unknown children remain refused.
See the [constructor audit](../../../docs/development/HUBBARD_EXTERNAL_CONTROL_CONSTRUCTORS.md)
for source codec failures and the nested source control-adder exception.

A short contributor path is tests/unit/test_hubbard_packed_context.py. The test
serializes the actual frozen source example, replaces only the coefficient
converter and verifies the entire resulting Program while source, Algorithms
and numerical execution owners are unavailable. Run it with the locked optional
reference dependencies installed:

```bash
python -m pytest tests/unit/test_hubbard_packed_context.py -q
```

When changing a constructor, preserve metadata validation and source failures,
then compare ordered dependencies and complete bound instructions. Reuse the
corresponding full-complex, measurement-branch, cleanup and resource evidence
only after proving identical Programs or bindings. Report measured primitive
instructions separately from analytical model nodes. Update the relevant
complete-source audit with any unsupported boundary.

QREF conversion stays in `qref_resources.py` and `_qref_ports.py`. Optional live
SDK metadata enters through Ecosystem's `_qref_source.py`, targeting the frozen
Qualtran 0.7.0 input contract. It converts all source objects before calling
these exporters and is removable independently if that external input contract
is retired. Native Programs and metadata export do not depend on this adapter.
Start with `tests/unit/test_qref_source_capture.py`: it compares complete large
schemas, isolated scalar occurrences and source-free JSON consumers. QREF
resources are declared model data; export emits no physical instructions.

`legacy_su2_factories.controlled_su2_factories()` supplies scoped SU2 controls for
callers that explicitly need them. It tracks actual constructor identity, reuses
CRz/ZPow owners and preserves the source-atomic controlled-Rx boundary. Default
normal SU2 mapping remains unchanged. Run `tests/unit/test_controlled_su2_source.py`
for both polarities, adjoints, complete complex operators, symbolic binding and
SDK-free append. The [SU2 constructor audit](../../../docs/development/RESOLVER_SU2_AUDIT.md)
separates primitive inventories, declared models and source limitations.

`legacy_hamiltonian_gqsp_factories.controlled_hamiltonian_gqsp_factories` accepts
separate ordinary and controlled GQSP contexts, associated with the actual
resolved walk/time/precision. It reuses the existing positive-control protocol
and negative predicate wrapper; both Always PREPARE calls stay uncontrolled.
Missing contexts fail closed. Numerical coefficient and phase derivation belongs
to Simulation, not this constructor. Start with
`tests/unit/test_controlled_hamiltonian_gqsp_source.py` and the
[complete source audit](../../../docs/development/HAMILTONIAN_GQSP_CONSTRUCTOR_AUDIT.md).

`legacy_constant_control_factories.constant_control_factories` retains AddK and
XorK constructor ownership in one compilation. It supports zero, one and two
nested positive scalar controls plus known adjoints, and the bare Add adjoint
needed by Always. The existing constructor and injected encoder own validation
and unsigned negative-value normalization; the context captures only validated
MSB bits. It neither guesses a child's semantics from its signature nor encodes
an unresolved symbol as zero. Unknown control/adjoint children require an
explicit supplied fallback. Negative and finite grouped/packed predicates reuse
the existing predicate owner and its positive-control provider. More than two
nested positive controls remain outside this scoped catalogue. See
[Nested constant controls](../../../docs/development/NESTED_CONSTANT_CONTROL_AUDIT.md).
Known-size Montgomery Split/Join qualification follows the original bit-size
guard, rather than treating unresolved modulus metadata as unknown storage.
Approved Proposal 130 covers this raw view. Symbolic fixed-point/bounded and
genuinely unresolved width constructor refusals remain intact. Run
`tests/unit/test_symbolic_montgomery_views.py` for original constructors, complete
raw operators, entangled spectator phase, reverse wire order and normal append.

Symbolic modular addition exact adjoints reuse explicit child inverses at the
same logical call boundary; source-refused constants remain declarations. See
`tests/unit/test_symbolic_modular_addition_adjoint_calls.py`.

`legacy_modular_control_factories` retains constructor provenance for the four
ordinary/controlled modular add/subtract owners, their exact inverse wrappers,
a positive additional control and the negative predicate wrapper. Existing
forward factories retain their current symbolic scope; added controls and
inverses in this catalogue require concrete widths and moduli. Unknown owners
require explicit fallback callbacks. Original symbolic source-success control
contexts remain a recorded native gap, not a source refusal or fabricated body.

# Code generation and interchange

Compiler owns this directory. It translates circuit instructions to OpenQASM,
QCIS and QIR text and reads supported OpenQASM back into native circuits.
`translate.py` dispatches formats, individual emitters own syntax, and
`target_emission.py` emits an already legalized target program. Target legality
and deployment packaging belong to their respective Compiler and Deployment
owners.

Allowed dependencies include Core IR and operator semantics, Compiler lowering
and target records, and the native Circuit type for import. These modules must
not choose execution backends, execute circuits or submit remote jobs.

The expert entries remain `flagquantum.compiler.translate`,
`flagquantum.compiler.openqasm.emit_openqasm` and the existing `openqasm_import`,
`qcis` and `qir` module paths under `flagquantum.compiler`. Change syntax in its
owning emitter or importer and add a round-trip or rejection case in the
matching test file.

```bash
python -m examples.synthesis.synthesis_offline_deployment
python -m pytest -q tests/test_openqasm_compiler.py tests/test_openqasm_import.py tests/hybrid_compiler/test_translate.py tests/hybrid_compiler/test_qir_emission.py tests/integration/test_synthesis_offline_deployment.py
```

The example captures a Bell-state Python `@qfunc`, emits OpenQASM 3, and prepares
an offline DeploymentPackage. The integration test verifies the emitted state
after reading the text back. No credentials or hardware are required.
