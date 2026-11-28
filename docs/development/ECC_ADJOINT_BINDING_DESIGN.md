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
