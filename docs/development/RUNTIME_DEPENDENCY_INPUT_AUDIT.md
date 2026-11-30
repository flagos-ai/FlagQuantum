# Runtime dependency declaration audit

The complete Q-0102 input is frozen Qualtran v0.7.0
dev_tools/requirements/deps/runtime.txt, Git blob
fa08f464886079ffbc362afb0f1207c912c0a7c6. It contains 27 ordered direct
requirements and no executable definitions. The native build remains governed
by pyproject.toml. Source verification dependencies belong to the isolated
reference environment and the existing requirement-lock tooling accepts an
owner-supplied input directory.

## Complete responsibility mapping

| Original direct requirements | Existing owner and operational evidence |
|---|---|
| attrs, cachetools, networkx | Reference object protocols and resource graphs, QREF source capture and call-graph suites |
| numpy, sympy | Native compiler numerical and symbolic boundaries, argument serialization and source setup tests |
| cirq-core | Optional Ecosystem Cirq translation and original decomposition comparisons |
| fxpmath, galois | Reference dtype conversion and finite-field arithmetic suites |
| nbconvert, nbformat | Notebook fixtures and actual notebook export in test_documentation_dependency_inputs.py |
| notebook | Isolated Notebook 7.5.1 application imports and actual module CLI version command |
| pydot, ipython, matplotlib, ipywidgets, plotly | Drawer and notebook/report presentation owners, documentation and physical-resource dashboard audits |
| dash | Physical-resource dashboard, actual callback source comparisons |
| quimb | Simulation tensor boundary, complete original file replay in test_quimb_original_file.py |
| qsharp, qsharp-widgets | Ecosystem resource estimator and actual notebook/widget consumer, RESOURCE_ESTIMATOR_INTEROP_AUDIT.md |
| qref==0.11.0, bartiq==0.12.1 | Compiler resource interchange, QREF_RESOURCE_FILE_AUDIT.md |
| pyzx | Optional reference tooling dependency, PyZX 0.9.0 QASM parsing, graph reduction and extraction witness |
| pennylane | Optional Ecosystem static conversion, installed 0.44.1 satisfies the unconstrained direct declaration |
| protobuf | Existing source argument and typed register wire consumers |
| typing_extensions | Existing reference typing declarations and consumer imports |
| mpmath | Compiler rotation synthesis numerical routines, ROTATION_SYNTHESIS_NUMERICS.md |

test_runtime_dependency_input.py verifies the exact source blob, all 27
ordered names, installed versions against every source constraint, and actual
module imports. Existing component evidence remains authoritative for gate
operands, complex amplitudes, measured branches, work cleanup and resources.
Dependency declaration and import checks emit zero quantum primitives and
provide no quantum resource model.

## Newly completed dependency witnesses

Notebook 7.5.1, PyZX 0.9.0, Lark 1.3.1 and pyperclip 1.11.0 reside in
runtime-input-deps. Their installed license files are checked. Notebook's
resolved binary dependency closure resides separately in runtime-notebook-deps.
The application is imported in a bounded subprocess with this isolated path.
No server is started. The source's unconstrained notebook requirement permits
this selected version. These environments leave framework dependencies owned
by their existing manifests.

The PyZX witness uses the native H/CX/T circuit export. The complete measured
QASM parses but graph construction raises KeyError(0) in PyZX 0.9.0's classical
discard handling. This original dependency limitation is retained in the test.
An explicitly projected unitary prefix is reduced and extracted with scalar
preservation, and its complex zero-input state matches native execution. This
is a prefix witness. Full measured-QASM graph conversion remains unqualified.

## Acceptance boundary

This audit covers the complete direct declaration input and its available
consumers. It does not certify the full frozen runtime environment lock,
transitive scientific extras, hardware execution, or a native PyZX adapter.
Q-0110 and the scientific lock parents retain those separate obligations.
The declined PySCF/JAX/JAXlib/ASE installation was not retried.

The concentrated declaration, setup, Quimb and dashboard batch passes 56 cases
with no skips. The first attempted QREF rerun lacked its isolated dependency
path and skipped 12 cases. Those skips are excluded from acceptance evidence
and the previously accepted complete QREF audit is reused.
