# Expert Compiler facade consumer closeout

## Existing migration scope

The approved final structure and internal-forwarder retirement require internal
consumers to use their authoritative implementations. The sixteen pre-existing
published expert Compiler facades remain public compatibility entries with the
individual bases and removal conditions already recorded in
`internal-forwarder-retirement.md` and its JSON inventory. This closeout changes
no public entry point, contract, definition, serialization identity or domain
responsibility and creates no new migration work package.

A source audit found 33 direct imports in 15 product files still going through
those expert facades. Integration coordinates rebinding those imports to the
existing Compiler implementations in `formats/`, `lowering/`, `optimization/`
and `topology/`. The consumers are Algorithms, the Compiler export surface and
pipeline, Remote adapters, extension admission, QEC measurement conversion,
Runtime planning, Synth, correctness validation and Twin. Their existing calls,
arguments, registration state, failures and scientific inputs remain unchanged.
The overlapping incoming correctness file must retain these import choices when
#1084 is reconciled; this does not extract a current-only validation package.

## Acceptance

Before rebinding, compare each imported public object with its implementation
owner in a real process. Preserve all definitions and non-import AST nodes.
After rebinding, run the existing public API, structure/import identity, facade
serialization, Compiler, extension, Services and affected workflow checks.
Public compatibility tests and user examples may continue to exercise the
published expert paths. They are not internal implementation consumers.

The Algorithms namespace also deliberately exports historical module objects
with `from . import name as name`; those are published namespace members, not
calls from a numerical implementation. Do not substitute canonical module
objects and silently change their identities. Partial relocation rows likewise
do not retire an entire module: ordinary imports from a remaining authoritative
module must not be removed solely because a few definitions moved out of it.

This declaration precedes the implementation commit. Exact-commit CI and final
G0 acceptance remain required before the complete restructuring is qualified.

## Public translation namespace initialization

The complete default suite exposed a required public initialization boundary.
Importing `flagquantum.compiler.translate` for the first time sets that child
module on its parent package. If the parent only imported the function from
`formats/translate.py`, this overwrites the published `compiler.translate`
function with a module. The previously qualified installed wheel preserves the
function after the same explicit child import; the initial closeout commit did
not. The public docstring examples exercise this supported workflow.

Therefore the Compiler public namespace retains its one existing
`from .translate import TRANSLATION_FORMATS, translate` initialization, so the
child is loaded before the function is bound. No new facade or forwarding
implementation is introduced. The 32 remaining audited imports bind directly
to implementation owners; this single public namespace binding is not an
internal numerical or workflow consumer. Two fresh-process regression cases
exercise implementation-first and published-first imports and call the same
public translation workflow. Public names, object identities and format output
remain unchanged. Removal requires a separately approved public API migration,
not an internal directory cleanup.
