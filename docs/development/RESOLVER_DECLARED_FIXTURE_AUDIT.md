# Complete declaration-only constructor and model ownership

The source is the complete Qualtran v0.7.0
`bloqs/for_testing/with_call_graph.py` at
`bcb17bb25360ed68ce3bc084645db3e929799389`. Its sole class has an empty
signature and declares one parallel composition, one serial composition and
an allocator-generated symbolic number of atomic calls. The corresponding
unchanged test file checks the generalized graph and classical refusal.

Compiler formats owns the exact serialized constructor key and rejects
unexpected arguments and nonempty signatures. The resulting Program contains
a bodyless function. Compiler component tracing now owns the existing declared
graph, moved from the teaching example without changing nodes or edges. The
example imports that same function. Native implementation imports neither
examples nor tests nor the reference package.

The complete serial and parallel dependencies retain their accepted atomic,
Split and Join model owners. The existing source comparison checks all seven
generalized edges, three leaf counts and the QEC model. The model declares
100*n + 600 T units. There is no emitted primitive count or physical workspace
estimate for this bodyless root. Physical binding rejects missing bodies and
source classical execution raises NotImplementedError. Complex amplitudes,
measurement branches and workspace cleanup are therefore outside this source
file's executable scope. The accepted executable composition dependencies
retain their separate tensor and lifetime evidence.

The current joint run passes 42 cases, including both unchanged source tests
and the graph, notebook, source-test and constructor consumers. Ten source
collection and parser warnings remain visible. Strict typing covers all four
changed Python files. Formatting, Compiler scope, architecture, IR, API and
whitespace checks are required before publication. Q-0876 remains open for
the remaining constructor catalogue.
