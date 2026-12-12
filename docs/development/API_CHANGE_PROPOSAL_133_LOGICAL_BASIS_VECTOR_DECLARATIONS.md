# Proposal 133 — Value-bearing logical basis-vector declarations

Status explicitly approved by the user on 2026-12-01. Implementation and complete
parent acceptance remain subject to the verification requirements below. The
approval question used the descriptive VALUE_BEARING filename; this existing
LOGICAL_BASIS_VECTOR_DECLARATIONS document is the complete approved draft.

## Source and observed gap

Locked Qualtran v0.7.0 bcb17bb25360ed68ce3bc084645db3e929799389,
simulation/xcheck_classical_quimb.py, constructs IntState and IntEffect using
the supplied value and register width before numerical admission. The complete
three-function audit in CLASSICAL_VECTOR_SOURCE_AUDIT.md records successful
construction of float, symbolic-value, zero-width and symbolic-width profiles.
Those profiles can fail later decomposition or contraction. Native executable
integer vectors already have complete gate, complex-branch and work evidence.
Their eager executable validation prevents the corresponding logical graphs.

FunctionRecord currently retains only name, blocks, entry and registers.
A signature-only replacement loses the supplied basis value. Encoding it in a
function name or canonical_payload would make semantics depend on unrelated
metadata and is excluded from this proposal.

## Contract

1. Core owns an immutable internal basis-vector descriptor containing the
   unsigned basis index as an owned int, float or SymPy Expr, plus state/effect
   direction. FunctionRecord gains an optional descriptor field with a default
   of None. Existing positional fields, equality and hashes retain their old
   behavior when it is absent. No stable root export is added.
2. The descriptor is valid only on a bodyless function with one unshaped quantum
   val port. Its direction must match RIGHT for a state and LEFT for an effect.
   Existing register descriptor validation remains authoritative. A descriptor
   cannot annotate an executable block or silently override a body.
3. Compiler's existing basis-vector owner constructs a value-bearing declaration
   when the source accepts construction but executable admission is unresolved
   or refused. Concrete supported integer vectors keep their current exact
   bodies. Finite caller graphs can call declarations through existing typed
   SSA, preserving source traversal and operand identities.
4. The classical-vector wrapper follows this constructor boundary for scalar
   values and array elements. NumPy booleans/integers normalize through existing
   admission. Float and symbolic values retain their exact owned value.
   Unsupported foreign objects are rejected explicitly, with no dynamic
   foreign protocol discovery in Core or Compiler.
5. Physical binding continues to require executable bodies. A declaration never
   implies allocation, preparation, release, projection or reset. Numerical
   consumers must either resolve a supported concrete vector through the shared
   owner or report their existing missing-body diagnostic. No numerical kernel,
   backend policy or arbitrary-expression evaluation enters Compiler.
6. Existing graph transforms that copy/rename declarations preserve the owned
   descriptor. Exact adjoint flips state/effect and port direction together.
   Interchange exports use the original val/bitsize constructor fields. Native
   formats with no representation reject the descriptor explicitly rather than
   dropping it. Existing bytes for records without descriptors remain unchanged.

## Ownership and verification

Core owns descriptor validation and identity. Compiler owns construction,
adjoint, graph transport and physical refusal. Ecosystem retains foreign values
at its boundary. Existing Simulation owners retain numerical execution.
Normal executable users continue circuit.append(op).

Acceptance compares complete source/native scalar and shaped call graphs for
float, symbolic value, zero width and symbolic width, preserving exact values,
registers, directions, order and connections. Descriptor validation negatives,
adjoint round trips, graph copy/export and missing-body binding diagnostics are
required. Existing concrete gate streams, measurement feedback, complex
amplitudes, private work cleanup and primitive/model inventories must remain
unchanged. Symbolic declarations emit no primitives or workspace. Strict typing,
format, scope, architecture, IR and protected API checks precede publication.
Q-0898 remains open until its complete responsibilities are verified.
