# Finite namespace import ownership

Before implementation: publish the reviewed literal import destinations for
Ecosystem, experimental.interop, Experimental domains and Runtime executor
namespaces. Preserve exact export order, lazy loading, optional-framework
isolation, returned module identities, executor caching and unknown-name errors.
The separately extensible adapter registry remains dynamic. No public snapshot,
compatibility wrapper or import-audit exception is added.

The existing supported workflow is unchanged: import flagquantum as fq, inspect
fq.experimental.distributed, and obtain its documented training workflow when
needed. Looking up namespaces must not initialize optional engines. Existing
adapter conformance and structure compatibility tests exercise those boundaries.

Integrated rehearsal evidence: 47 API/adapter cases, 269 complete compatibility
and adapter boundary cases, and 282 Experimental/executor/API cases passed in
their recorded selections. Replay against the actual publication tree before
committing. These counts do not certify whole integration or final artifacts.

Publication-tree replay: all 242 complete namespace, adapter-boundary, structure
compatibility and public API cases pass in 90.49 seconds. Full architecture,
Ruff, Black and whitespace checks pass. No public contract was regenerated.
