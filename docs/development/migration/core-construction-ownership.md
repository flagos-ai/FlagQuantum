# Core and construction implementation ownership

## Integration declaration

The approved structure assigns mutable Circuit spelling installation and
program-level composition adapters to Compiler construction, while Core retains
backend-neutral operator and IR semantics. At qualified source `923e8e26f`,
registration already lives in Compiler, but its method installer and the
per-instruction program adapters still live in two private Core modules.
The complete main/incoming/common-ancestor census confirms that #1084 has not
changed these two files. They can be relocated independently within existing
PR #1361; this does not add a work package or change the remaining joint gate.

Move `core/_gate_methods.py` to `compiler/construction/gate_methods.py` and
`core/_composition.py` to `compiler/construction/composition.py`. Rebind all
operational consumers and retire both old modules without forwarding files.
Use the existing whole-file relocation ledger for historical source identities.
Keep contracts, API snapshots, numerical inputs, refusal phrases, tolerances,
seeds, budgets and existing behavior assertions unchanged.

## The Core rule stays in Core

`core.controlled_instructions` is a published Core semantic entry. Its approved
basis, `FQ-CIRCUIT-CONTROL-20261022.md`, explicitly requires callers to share this
rule and forbids importing an implementation layer into Core. It remains at its
current definition, byte-for-byte unchanged; no new facade or table is added.
The isolated three-file prototype passed behavior tests but introduced a
Core-to-Compiler import and was rejected before editing the qualified worktree.
The corrected two-file prototype passes the architecture and API gates and all
604 existing construction tests. Both the rejected design and the first
14 source-locator failures remain retained as preflight evidence.

## Public identities and source readers

Circuit and DynamicCircuit keep their existing public classes, MRO, signatures,
serialization and shared method objects. The generated method's private
implementation-origin assertion follows the actual new Compiler module; no
`__module__` value is assigned to conceal a move. Preserve every other assertion
in that runtime-typing scenario. Existing contract tests resolve implementation
and refusal-message source paths through the same relocation ledger and still
check the actual source and every original phrase and trigger. The contracts
themselves are not rewritten. Public API protection explicitly permits private
implementation changes while protecting public signatures and behavior.

## Scope and acceptance

Integration checked the complete 27-path consumer, test, documentation, ledger
and archive-checker scope before implementation. Keep all 102 existing retained
public entries unchanged. Add exact retired-file archive rejection and real
wheel/sdist refusal cases, and extend the existing canonical-first retired-import
scenario. Update Core and construction contributor instructions to describe the
actual boundary rather than claiming all construction machinery was moved.

Before publication, require the original construction, contract-reader,
registration, typing, API, architecture, source-owner, packaging and cold-import
checks; complete original default tests; real isolated wheel/sdist builds and
independent installation; unchanged scientific and public protocol evidence.
The new source needs its own first-attempt CI with every executed job below
600 seconds, including preparation and upload. The sealed 923e qualification
remains separate and does not qualify a later commit. Core IR and the remaining
#1084 integration, complete developer-distribution union and final G0 retain
their original closeout requirements; Rust remains deferred.

The explicit type check of the scoped contract reader also exposes loop-local
names reused for unrelated formula strings, flags, tensor references and counts,
and a schema lookup reused after a non-optional loop binding. Rename only those
locals for type clarity; retain every value, comparison, tolerance and refusal
message. The original type-check observation remains retained.
