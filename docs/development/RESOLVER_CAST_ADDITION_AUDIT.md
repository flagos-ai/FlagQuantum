# Complete concrete cast addition constructor

Qualtran v0.7.0 `for_testing/casting.py` at
`bcb17bb25360ed68ce3bc084645db3e929799389` contains TestCastToFrom. Its
default width is four. The signature orders unsigned a before unsigned
fixed-point b, both MSB-first. The graph casts b to unsigned storage, adds a
into b, then casts b back to its original fixed-point descriptor.

The accepted executable graph now lives in Compiler layout, moved unchanged
from the test fixture. Compiler formats resolves the exact source key, default
and explicit concrete widths, validates the signature and scopes helper names.
The existing test imports this owner. There is one implementation of the
Cast/Add/Cast sequence and the shared arithmetic component owns its carries.

Existing width-one and width-four comparisons check every emitted gate,
operand and measurement feedback against the unchanged reference. They check
full complex states on all measurement histories and zero carry workspace.
Width one also runs through circuit.append(op). The new serialized entry
resolves to exactly the same Program and physical binding at widths one, two
and four, including a reversed physical port. The source default decomposition
test is included in the joint regression.

The two casts add zero physical primitives. Emitted counts are exactly those
of the shared adder, whose source primitive comparison is retained. Source
QEC estimates belong to the separate accepted addition resource owner. This
batch introduces no new model or alternate T conversion. Symbolic and
nonpositive constructor widths remain outside this concrete intake and must
not be inferred from the accepted physical widths. Whole resolver Q-0876 stays
open for broader catalogue and graph construction.
