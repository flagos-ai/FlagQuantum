# Complete interior allocation constructor and graph ownership

The source is Qualtran v0.7.0 for_testing/interior_alloc.py at
bcb17bb25360ed68ce3bc084645db3e929799389, blob
1a25add1c9b802bd67079168cd8acfcc599d9cba. Compiler registers now owns the
existing interior_workspace_fixture and its typed signature. The teaching
example imports that owner, retaining its existing helper names and width
model consumers. Compiler formats owns explicit InteriorAlloc constructor
dispatch and validation. No native implementation imports examples or tests.

The complete source graph allocates an n-bit middle word, swaps x with middle,
swaps middle with y and frees middle. Quantum words are MSB-first and THRU.
The caller owns x and y, and the builder owns the leased middle word. The
source succeeds with clean release on the clean-y subspace. For arbitrary y,
the physical middle word retains that input and the source classical free
refuses it. Existing complete tensor and outside-subspace residual witnesses
remain explicit. Physical release is not a reset or an unconditional work-zero
guarantee. There are no measurements.

Depth-zero original serialized constructors resolve to exactly the existing
native graph, including symbolic width declarations. Renaming scopes all
helpers consistently. Symbolic children remain bodyless and physical binding
refuses them. Zero concrete width retains a declaration but no fabricated
source body. Negative width remains subject to the existing descriptor refusal.
Original zero-width decomposition and deeper serialization fail because the
source omits empty input ports; negative deeper serialization also fails.
Those original defects retain the existing acceptance boundary.

Current direct constructor/foreign/workspace regression passes 31 cases. Joint
width-query, protocol, constructor and dependency regression passes 81 cases
with 20 original protobuf warnings. The unchanged original test and immutable
source checks remain exercised by the accepted workspace suite. Strict typing
covers all four changed Python files. Black, Ruff, Compiler scope, architecture,
IR/API and whitespace checks pass.

At width n the concrete graph emits 2n SWAP primitives and leases n clean
work wires. The source model separately declares 2n Clifford units and peak
3n logical wires. Full complex amplitudes and work-zero on the valid clean-y
subspace are reused through the exact same Program and physical binding.
Q-0876 remains open for the broader constructor catalogue.
