# Canonical circuit payload validation and projected replay

Status: candidate implementation note. The existing ProgramArtifactV2
contract, approval record, serialized envelope, and public callable signatures
remain authoritative.

For an exact primitive subset of the existing canonical CircuitIR payload, the
constructor may establish the encode/decode round trip by validation of the
payload's structure and registered gate signatures. This subset has only
matrix-free, unconditioned, numerically bound standard gates. Its observable
array is empty and its measurements are empty or the canonical full-register
sampling request. Its metadata contains only untagged JSON values. All cases
outside this subset use the existing CircuitIR decode and re-encode check.
Entry limits, bytes, digest, parameter binding, and error contracts are unchanged.

Projected terminal-sampling receipt replay may read only the header of a
source in this subset after independently validating its full canonical payload
and digest. The full source remains the input to source recompilation. Normal
receipt binding, gate parsing, native target checks, and logical readout checks
still run on the received executable. An externally submitted source never
acquires a provenance exemption from this optimization.

Acceptance compares canonical envelopes, package identities, device output,
and samples with the full codec. It exercises malformed input and tagged,
symbolic, and unusual-measurement fallbacks before the timed comparison.

The projected receiver reconstructs the expected executable fields from its
independently checked device receipt. It may compare that canonical body
directly to the received V3 envelope and recalculate its identity, avoiding a
second V3 object with the same fields. This is subject to the same field,
payload digest, envelope identity, freshness, and device replay checks.

For an exact V3 envelope, the constructor can determine its bounded encoded
length from the canonical identity payload and its one additional identity
field. This uses the same byte-count rule as the V2 envelope and leaves
serialization, envelope limits, and subclass behavior unchanged.
