# Incoming #1084 increment 0e54f67

Owner: Integration. This is a source intake audit, not executed incoming-test
evidence or architecture acceptance.

The comparison from `4cfa225778ed89a31ac110ed9c9b5462151ba12e` to
`0e54f67e48d1b05accf59973d65e843d217b6626` contains 13 commits and 36 changed
files. Complete blobs for all 36 files were downloaded and independently
verified using their Git blob SHA-1 identities. #1084 remains open and draft.

The only production file changed in this increment is
`flagquantum/compiler/formats/_legacy_expression.py`. Its symbolic decoding
changes retain special-function, factorial-product and combinatorial-sequence
constructors and named mathematical constants. Explicit integer, exponent and
eager-evaluation budgets remain part of this boundary. Preserve these semantics
when reconciling the complete Compiler family; do not replace them with the
older main implementation or expand the decoder to unrestricted evaluation.

The new large Hubbard test constructs the actual 21-bit QPE dependency graph
with 18,867 functions and 20 power programs, then verifies its program record
and named-register boundary. It does not execute the complete flattened
numerical program. Other test changes strengthen optional-import collection
boundaries across arithmetic, alias, Fourier, phase and Hubbard families.
Logical basis-vector declarations are a proposal, not an implemented capability.

The incoming runtime-dependency audit accounts for all 27 ordered direct
requirements in its frozen reference input. Its new tests check the input Git
identity, installed versions, imports, license-file presence, an isolated
Notebook command and a PyZX unitary-prefix witness. The measured-QASM graph
conversion still raises the recorded PyZX error. The audit explicitly excludes
full transitive scientific locks, hardware execution and a native PyZX adapter.
Those reported reference-environment results were not replayed by this intake.

The container-tooling update records command replacement and failure-cleanup
evidence while explicitly retaining missing real Docker/platform acceptance.
Q-0093 and Q-0111 remain open. Its new development tools must join the complete
incoming developer-distribution inventory and installed-entry-point acceptance;
they do not justify retaining old internal forwarding paths.

This increment does not close the five coupled remaining migration families:
Core program/construction, Compiler rotation mathematics, Simulation numerical
families, Drawer assets/renderers, and the complete developer-distribution
union. Final G0 acceptance and Rust implementation remain deferred until their
existing integration conditions are met.
