# Controlled phase dependency

The locked Qualtran v0.7.0 `Controlled(CZPowGate)` parent has three available
calls: `Controlled(And)`, `CZPowGate`, and `Controlled(And.adjoint())`.
The former positive complex-phase adapter instead converted the raw Cirq
controlled-CZ gate into fifteen elementary calls. Its operator was correct,
but that did not preserve this available parent decomposition.

Compiler now owns that three-call composition in
`registers/primitives/controlled_rotation_component.py`. The external control
is a scalar QBit; the two data QBits are MSB-first through ports. The first
call produces the conjunction target; the last consumes it. All private
storage belongs to these children. Ecosystem selects this composition for
the positive phase's signed-one stages in both directions.

The source controlled directional And has no body. Its explicit native
realization lives separately in `registers/control/controlled_and_component.py`.
It computes a private two-input prefix, computes or erases the target using
the existing canonical And, then erases the prefix. Source opacity is not
represented as an invented upstream primitive decomposition or price.

The isolated parent is checked against the original three-call bit lineage,
including produced and consumed target ownership. Every public basis column
and a complex superposition are checked against the original controlled
operator in all sixteen raw measurement histories. Each branch has scalar
weight 1/4 and returns private work to zero. A Boolean-support certificate
independently proves all branch obligations.

| Inventory | Native primitive realization | Original source model |
|---|---|---|
| Parent logical calls | 3 | 3 available decomposition calls |
| T/T-adjoint gates | 16 | Controlled And default query is unavailable |
| Measurements | 4 | No successful whole-parent default estimate claimed |

Mean integration retains full public complex columns in both directions,
normal SDK-free append and dynamic trajectories. One-bit-precision control
fixtures exhaust up to nine raw outcomes; higher precision uses the complete
erasure certificate plus zero, one and alternating explicit histories.
This is a documented change in verification domain because the source-shaped
dependency introduces additional measured private work. Prior generator
snapshots remain valid for that separate protocol.

This dependency does not close the complex-phase constructor parent. Repeated
controls, mixed wrapper ownership and symbolic constructor admission require
their own complete-file disposition. No Core operation or public API changes.
