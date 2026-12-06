# Proposal 134 — Preserve logical basis constructor width

Status proposed, awaiting explicit user approval.

## Observed gap

The unchanged Qualtran v0.7.0 _IntVector constructor with SymPy Integer(1)
bitsize declares QBit storage but refuses decomposition because the constructor
width is a SymPy expression. Both directions reproduce this behavior. A native
QBit signature cannot distinguish that constructor from built-in integer width1.
Proposal133 retains value and direction, with width inferred from the port.
That loses information for this source-defined profile.

## Contract and ownership

Core BasisVectorDescriptor gains an optional constructor_bitsize field after its
existing fields, defaulting to None. It accepts the existing owned SymbolicInt
vocabulary. None retains the inferred-port behavior. An explicit width must equal
the declared physical width as a symbolic expression, be nonnegative when
concrete, and retain its original int versus Expr identity. Concrete range
validation uses the original constructor width, preserving the source symbolic
bypass. Existing descriptor-free FunctionRecord behavior remains unchanged.
Descriptors remain limited to bodyless scalar quantum val declarations.

Compiler's existing integer basis owner accepts an internal keyword-only
constructor_bitsize override. It uses that original width to decide whether
physical decomposition is available while retaining the actual declared port.
The existing basis factory supplies the serialized bitsize to that owner.
Adjoint and graph transforms preserve the field through existing dataclass copy.
Component export writes the original constructor width. Unsupported physical
formats retain their explicit descriptor refusal. No new Core instruction,
stable root export, numerical implementation or user entry point is added.
Normal executable use remains circuit.append(op).

## Verification

Compare unchanged source construction, QBit signature, decomposition refusal and
serialized constructor width for both directions and SymPy Integer(1), including
negative and overflow values whose range check is deferred by symbolic width.
Validate incompatible width negatives. Verify graph copy, exact adjoint,
component-library round trips and physical refusal. Reuse existing complex
amplitude, cleanup and resource receipts for executable vectors. Run strict
mypy, Black/Ruff, scope, architecture, IR/API and concentrated regression before
publication. Q0898 remains open until complete source responsibilities close.
