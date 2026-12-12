# Exact source adjoint binding for curve components

This is the next G2 implementation batch after 72053403d. It does not declare
parent acceptance. Frozen source: Qualtran v0.7.0,
bcb17bb25360ed68ce3bc084645db3e929799389.

## Confirmed missing paths

The unchanged ordinary adjoint constructors expose six ECAdd calls, 24 coordinate
calls, 28 product calls and five window calls. Native constructor resolution
currently reports a missing Adjoint factory. The source owner inventory includes
all six inverse stages, with 20/24/24/28/16/61 immediate calls at width three.
Receipts are g2-curve-inherited-protocol-intake-20261129.json and
g2-curve-adjoint-owner-intake-20261129.json in the working reference ledger.

## Ownership and interface

Compiler owns reversal of typed stored calls through the existing
adjoint_component_hierarchy and adjoint_component_calls. Side-specific ordered
ports use Signature.adjoint(); words remain MSB first. Allocation/free and
Split/Join inverses must reuse existing authoritative view and lifetime owners.
An unknown computational leaf must raise a missing-exact-owner error.

Ecosystem owns source constructor fields and the compilation-local binding of
those known constructors to complete native Programs. Original arguments and
orientation must survive wire transport, and generated wrappers must retain
their context. Do not introduce foreign SDK objects into Core or Compiler.
Keep the existing circuit.append(op) entry and serialized schema.

Exact computational leaf pairs must come from their existing owners: modular
addition/subtraction/doubling, Kaliski inversion, dirty Montgomery multiplication,
And compute/erase, basis state/effect and literal Pauli/bit gates. Reuse supplied
pairs only after full definition matching. A shared signature alone does not
establish an inverse. Source-refused declarations require explicit, named
constructor ownership; do not infer their semantics from an ABI.

Measured lookup erasure must retain its promised input domain and an explicit
known forward counterpart. Never reverse measurement, reset or classical
feedback instructions. Preserve the original logical source call boundary;
where a source body is absent, record the actual refusal rather than inventing
an executable placeholder or a zero resource cost.

## Acceptance

First bind the four complete ordinary adjoint roots and all directly required
stage inverses. Compare available source calls, operands, port directions and
leaf refusals. Reuse unchanged primitive, full complex-amplitude, measurement
history, clean-work and resource certificates only after complete owner equality.
Check original serialization at depths zero/one and SDK-blocked native resolution.
Separate primitive emissions, logical call counts, signature widths and source
resource estimates. Retain the source nested-model errors already recorded.

Commit Compiler transformation support and Ecosystem constructor binding
independently. Run concentrated regression and strict checks at the batch end;
then review the complete existing ECC file audits before closing Q-0457,
Q-0458 or Q-0460. Do not enter G3 or merge the integration PR.


## Next dependency: symbolic modular subtraction

At the published d34c3e8f0 baseline, finite-width symbolic-modulus inverse
parents remain source successes and native failures. First factor the existing
ModSub/CModSub symbolic shell without changing its forward Program identity.
The interface retains MSB-first x/y, an optional leading scalar control at either
polarity, the exact modulus expression, and an explicit inverse direction.
Compiler owns the five-call complement/load/add/unload/complement composition;
no numerical encoding or SDK object belongs here.

The two direct constant declarations are distinct semantic roles even when
both expose the same word ABI: load uses p+1 and unload its exact inverse.
Bind their inverse partners by the known five-call constructor positions and
explicit constant direction. The modular accumulation child uses the existing
complete symbolic addition/inverse owner; bitwise complement is an exact pair.
Unknown declarations still fail. These symbolic Programs remain unexecutable at
the actual original unresolved AddK leaves and are never assigned zero cost.
Compare every available source layer, both control polarities and exact direction
witnesses. Prove old forward Program identity before reusing numerical evidence.
Then connect this dependency to the five outstanding ECC inverse parents and
retain source-refused multiplier/scaling leaf roles explicitly.


The ECC constructor adapter supplies the exact n/mod/window context for two
additional named leaf roles. The original multiply declaration is paired with
the opposite dirty-Montgomery direction using the same constructor parameters;
its directional signature is checked after identifying its source-owned name.
The controlled_correction declaration is the positive-controlled p+1 AddK from
ModNeg/CModNeg and receives its explicit adjoint with the same target dtype.
These identities come from the existing raw constructor owners, not arbitrary
matching word signatures. Other unknown declarations continue to fail closed.


## Single symbolic-subtraction authority

Control-dependency inspection identifies the existing
legacy_symbolic_modular_controls.symbolic_modular_subtraction_program as the
shared authoritative shell. Twenty-four complete reachable definition
comparisons cover two word kinds, two modulus expressions, both directions and
all three control choices; they match the newly introduced wrapper literally.
The ordinary constructor and ECC inverse selector now call the existing owner,
and the duplicated wrapper is removed. Only unreachable forward definitions
were different in inverse artifacts. Exact load/unload roles, direct source
calls, logical outputs and numerical promises are retained. This consolidation
precedes inverse/control composition so callbacks match one authoritative body
rather than maintaining equivalent copies.


## Control of exact adjoints

Follow the source protocol order: build the ordinary exact adjoint, then apply
scalar controls to that stored call graph. The initial reverse-of-controlled
prototype retained different bookkeeping occurrence labels (10 versus 8);
source-ordered control-of-adjoint prototypes match all 28/24 product/coordinate
calls and available dependencies. Keep that construction order in production.

Ecosystem owns inverse/control constructor recipes, independent control counts,
modulus/window context and explicit directional refusals. Compiler continues to
own typed graph reversal/control and the shared arithmetic bodies. Curve-stage
signature lookup and declared-control ports have one shared owner reused by
forward, inverse and window composition. Data remains MSB first; new scalar
controls prefix existing ports. Stage inverses reverse LEFT/RIGHT ownership,
including five flags and the slope word; private work belongs to its existing
arithmetic owner. All six inverse stages compose in reverse stage order. Window
inverse composition retains source lookup and erasure counterparts and the
inverse ECAdd child. No measurement/reset reversal, empty-ABI inference, model
substitution, frozen-source edit or new public entry is permitted.

The specialized Controlled.adjoint protocol returns control-of-adjoint, whereas
an explicit Adjoint(Controlled(...)) reverses the already-controlled graph.
The latter retains different bookkeeping occurrence order and is not replaced
by the former. Its constructor uses the actual stored controlled graph and explicit
arithmetic/directional owners. Further controls preserve that stored order;
the ordinary-inverse parity alone never selects a replacement graph.


## Directional-parent audit correction

The generic atomic-leaf utility treats any directional signature as a stopping
boundary. Used unchanged on an ECC inverse stage, it stops at the entire parent
and cannot prove the internal calls. The curve-specific comparison now expands
stored ECC stage/root/window parents explicitly, including Adjoint and control
wrappers, while preserving genuine unavailable leaves and complete exact Add
certificates. The symbolic-window check independently requires real source
multiplier leaves and their exact rounded history widths.

This deeper audit found a flattened control-clause wrapper in the shared
controlled equality predicate. It now delegates to the existing positive
controlled MultiControlX owner, retaining separate scalar and array ports.
Both SDK profiles pass the internal call/operand and primitive checks, complex
channels and work cleanup. Measured primitive counts and source model costs are
recorded separately in the batch evidence.

The audit also found that literal recursive reversal was applied inside XOR,
controlled XOR and MultiControlX constructors whose source adjoint protocols
return the same constructor. Full-definition matches now select those exact
self-adjoint owners, including the double-width comparison words used by curve
flag cleanup. No self-adjoint action is inferred from matching signatures or a
mathematical involution alone. Historical shallow-helper passes retain only
the shape/transport evidence they actually exercised; ECC parents remain open
until the corrected full comparisons and file audit complete.

## Constructor-resolution lifetime

Inverse control composition keeps its stage, arithmetic and six-stage root
owners inside one CurveInverseControls instance created by the constructor
catalogue. Keys contain the complete source fields, exact Python storage types,
direction, activation and scalar count. An integer and an equal-valued symbolic
integer cannot alias in this context. Boolean control counts are rejected before
lookup. Independent catalogues retain independent contexts; no SDK object or
global IR cache is retained. Namespace import still determines helper ownership.

The shared source-check helper also reuses its existing complete-definition
matcher within one verified immutable Program. It performs the same literal
comparison of fields, operands, feedback and physical context, while avoiding
repeated whole-module validation for each identical constant owner. Neither
change removes a source comparison or changes an execution promise.


## Explicit reverse-of-controlled ownership

The controlled-adjoint module owns reversal of the stored stage graph through
exact arithmetic pairs and constructor-identified multiplication/state/effect
roles. Shared port helpers validate every register, history width and direction;
the only allowed metadata difference is the documented source-codec modulus
omission. The opposite declaration preserves the original storage metadata.
Unknown declarations remain unmapped, and no declared action or price is inferred.
The inverse-control context supplies arithmetic dependencies to both the reverse
module and the stored-control module; neither selects an execution backend.

The constructor catalogue retains immutable Programs alongside their source
recipes. A second explicit adjoint restores the complete original owner. A
subsequent positive control transforms the actual stored graph, and that marker
survives namespace changes and further adjoints. The six-stage and point-window
parents follow the source child-adjoint protocols. Their available source layers
are compared independently; stage-level raw reversal is not substituted by
ordinary-inverse parity. The Compiler additional-control helper uses the actual
first function's entry name, matching its existing component-control interface.


## Independent flag arithmetic domain

The flag-stage inverse at n=3, modulus=5 has twenty source calls and does not
use dirty Montgomery multiplication. Exact-adjoint candidate selection excludes
that unrelated multiplier unless a five-port candidate exists; a complete body
match remains mandatory before assigning any exact owner. This avoids imposing
the multiplier's stronger carry-width condition on an independently valid stage.
The controlled constant correction uses its existing exact addition pair, retaining
the source self-adjoint XOR loader order even for constants with multiple set bits.
The corrected full-layer comparison passes this independent-domain regression.
This does not extend the accepted domain of the multiplier or waive source failures.


## Predicate-control inverse ownership

The Ecosystem catalogue records the existing ControlledViaAnd factory's child
and ordered control specification within the same compilation context. An
explicit adjoint reconstructs the predicate around the exact child adjoint,
using the original positive-control provider. This follows the source three-call
compute/controlled-child/uncompute protocol for negative and grouped controls;
it does not reverse measured primitive instructions or infer a child inverse
from its ports. No Compiler contract or public entry point is added.

Symbolic modulus and multiplication-window comparisons use the actual original
wire's reconstructed constructor. The frozen source codec itself discards
positive/integer symbol assumptions. The tests assert this source transport
boundary separately, keep complete register equality, and compare all available
layers after reconstruction. Symbolic word-width roots retain their available
six/five calls, with each unavailable child independently reproducing its source
decomposition refusal and physical binding rejecting missing bodies.
