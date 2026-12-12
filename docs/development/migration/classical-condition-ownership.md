# Classical condition ownership

Before implementation: relocate the existing internal Core classical-control
module to core/classical/control.py. Update every Python import and dynamic
import literal, remove classical_control.py without forwarding, and retain
all implementation ASTs and export names. No metadata schema, API baseline,
scientific assertion or numeric tolerance changes. Register exact source
relocation identities. This publication slice uses its own source implementation;
it does not copy incoming PR1084 changes from the integrated rehearsal.

After this base relocation is qualified, migrate the two exact condition-clause
validators from Runtime into this Core owner, update both callers directly and
remove their old private bindings. Preserve all rejection semantics.

Base relocation qualified:113construction/classical/hybrid/relocation tests passed
5.52s, old file absent and all function ASTs identical. Proceed with the declared
exact validator extraction using this branch's original Runtime definitions.

Final behavior replay288passed4optional skips68.70s; public API and complete
architecture gates passed. Relocation reader found one older private predicate
retirement row still targeting the deleted flat Core path. Correct only its
canonical target to classical/control.py, preserving its original retirement
rationale and symbols; then rerun relocation reader and focused tests.

Final qualification:288passed4optional skips68.70s,30focused map/classical tests
passed1.11s. Complete public API, architecture and vocabulary gates passed after
correcting the old private predicate retirement destination. RuffBlack checks
passed23Pythonfiles; all moved function ASTs preserved. Old flat module absent;
no compatibility facade or private forwarding names retained. Final distribution
and exact published-head CI remain pending, and this does not certify incoming
PR1084 or the full Circuit/DynamicCircuit construction migration.
