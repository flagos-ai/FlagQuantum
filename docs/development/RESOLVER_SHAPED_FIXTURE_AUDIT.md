# Complete shaped demonstration constructor group

The complete four-class source is Qualtran v0.7.0
for_testing/many_registers.py at bcb17bb25360ed68ce3bc084645db3e929799389.
Compiler layout now owns the previously accepted multi-register graph and
three companion signatures. Tests retain imports of that authoritative owner.
Compiler formats owns the four exact constructor keys and validates empty
arguments and the full ordered register signature.

TestMultiRegister has xx QBit, a row-major 2x2 array yy of two-bit opaque
words, and an opaque three-bit zz spectator. The graph applies X to xx,
splits each yy word, applies CX and rejoins it, then splits and rejoins zz.
The same shared bit-gate wrapper supplies the accepted atomic X and CX
interpretations. Native implementation imports no tests or reference package.
Physical binding preserves all twelve caller-owned wires. There are no
auxiliary leases, measurements or feedback branches.

TestBoundedQUInt and TestQFxp remain bodyless declarations, matching their
original lack of decomposition. TestMultiTypedRegister retains its full typed
signature as a declaration. The unchanged original deeper serialization and
decomposition fail because d's unsigned type is connected to a signed
fixed-point port. This defect remains recorded and no executable identity is
invented for the failed graph.

The existing foreign-library regression now uses the production factory
instead of an inline test factory at serialization depths zero, one and two.
It verifies deterministic wire round trips, all source-success constructors,
the original typed deeper-serialization refusal and bodyless binding refusal.
Executable cases use permuted physical ports and compare the full complex
4096-amplitude vector through circuit.append(op). The source graph comparison
also verifies ordered component calls, operands, spectator identity and
absence of work leases.

Measured physical inventory is one X and four CX on twelve wires. Original
QubitCount is twelve. Original QECGatesCost refuses because the two-bit leaf
has no cost implementation. The synthetic atomic T model is separate from
the emitted gate inventory. This batch preserves that model refusal.

The concentrated regression includes the unchanged original source test and
logical-register consumers. Strict typing covers both owners and the two
changed test modules. Whole Q-0876 remains open for the remaining catalogue.
