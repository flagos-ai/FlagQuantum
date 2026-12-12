# Construction package ownership

Before implementation: retire compiler/_construction entirely. Move its Python
frontend to compiler/frontends/python and its analysis, semantics, verification,
scheduling, codegen, mcx and program records to compiler/construction. Reuse the
existing construction initializer and README. Rewrite imports by resolving their
original package context, then apply the reviewed canonical module mapping.
Preserve all source definition bodies, runtime behavior and frozen contracts;
retain historical relocation origins while updating their physical targets.
Do not copy PR1084 implementation changes from the rehearsal. No internal
compatibility facades or forwarding aliases are permitted. Verify complete
construction/hybrid workflows, API, architecture, vocabulary and packaging.

First focused replay149passed2failed: dynamic test f-string still appended the
retired frontend segment; dependency test accidentally expanded its scope to
pre-existing operator registration/composition helpers when roots merged.
Update the hook to the canonical Python frontend. Retain original strict
pipeline dependency coverage across its six stage directories, records/mcx,
and the separately moved Python frontend; do not exempt execution imports in
those original sources. Global architecture continues covering every module.

Focused corrected replay151passed3.03s. Complete architecture and frozen API
passed. Program frontend imports compacted using valid relative owners to1234
lines under unchanged1250ceiling. Two unrelated benchmark formatting-only edits
were restored. Fullcompiler/hybrid suite and vocabulary gate running; do not
claim this broad migration qualified from the focused pass alone.

Pre-implementation vocabulary reconciliation: the formerly private package
exposes three wire-named parameters, one candidate field and seven private
helper parameters after relocation. Rename these internal identifiers to
qubit names and update exact verify_bindings keyword call sites. Preserve
serialized diagnostics, CircuitIR compatibility keywords, numerical expressions,
source tolerances and all frozen vocabulary ledgers. No baseline remeasurement.
The full compiler/hybrid replay passed 2415 tests; five fresh-process hook and
dependency tests passed after enumerating both canonical package roots.

Documentation review found the retired root README contains detailed profile
semantics beyond the short domain overview. Preserve it in construction/PROFILE.md
and link it from the concise canonical README; rewrite relative frontend links.

Final product replay: 2415 passed in 37.80s. Initial identifier rewrite
accidentally changed Instruction.wires attribute accesses; restored those exact
record fields before the passing replay. Five renamed implementation modules
match their historical non-import AST after only the reviewed identifier
normalization. Relocation reader reports zero errors. API and architecture pass;
final vocabulary gate passes without modifying any frozen baseline. Ruff and
Black pass across 251 Python files. Setuptools discovers all canonical packages
and no retired package. PROFILE.md relative links resolve. Full built artifact
and published-head CI acceptance remain pending; do not claim them from package
discovery. Supplemental policy/census tests are still running.


Before CI link repair: current a3 quality and core shard0 both reject stale
Compiler README links after package retirement; quality additionally identifies
frontend/codegen parent anchors and the density module link. Update all eight
reported links to canonical directories/profile anchors and correct adjacent
owner descriptions. Preserve detailed documentation, tests and checker rules.
Run both exact hygiene test and full documentation link gate.

CI link repair qualification: full checker inspected2001Markdownfiles with all
local targets/anchors resolving. Exact failed hygiene test1passed0.29s. No
checker/test exclusions or contract changes; diffcheck passed.
